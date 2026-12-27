//! A polite, multi-threaded crawler for personal websites.
//!
//! Politeness rules:
//! - robots.txt is fetched before any page of a host and obeyed (RFC 9309);
//!   5xx or unreachable robots.txt means "stay away", 4xx means "allowed".
//! - At most one request in flight per host, spaced by max(min_delay,
//!   Crawl-delay). Hosts asking for more than max_delay are skipped.
//! - 429 and 503 double the host's delay. Repeated failures retire the host.
//! - Pages are capped in size and count per host; only HTML and feeds are read.
//! - The User-Agent names the bot and links to this repository.
//!
//! Each worker thread owns the hosts whose hash maps to it, so per-host state
//! needs no locks. Links to hosts owned by other workers go through that
//! worker's inbox.
const std = @import("std");
const url_mod = @import("url.zig");
const robots_mod = @import("robots.zig");
const html = @import("html.zig");
const spam = @import("spam.zig");
const simhash = @import("simhash.zig");

const Allocator = std.mem.Allocator;
const log = std.log.scoped(.crawl);

pub const Config = struct {
    seeds_path: []const u8,
    blocklist_path: ?[]const u8 = null,
    out_path: []const u8,
    workers: u32 = 32,
    max_pages: u64 = 50_000,
    max_pages_per_host: u32 = 40,
    max_hosts: u32 = 20_000,
    /// Hops from a seed site at which a newly seen host is still admitted.
    max_new_host_depth: u8 = 1,
    /// Use only the first N seed sites (0 = all).
    seed_limit: usize = 0,
    min_delay_ms: u32 = 2000,
    max_delay_ms: u32 = 30_000,
    time_budget_s: u64 = 3600,
    max_body: usize = 1 << 20,
    timeout_s: u32 = 15,
    user_agent: []const u8 = "SmallWebBot/0.1 (+https://github.com/Addonay/small-ws)",
    robots_token: []const u8 = "SmallWebBot",
    max_outlinks: usize = 100,
    /// Page files from earlier attempts: their URLs are not fetched again,
    /// count toward their host's budget, and their links seed the frontier.
    skip_paths: []const []const u8 = &.{},
};

pub const Stats = struct {
    requests: std.atomic.Value(u64) = .init(0),
    pages_ok: std.atomic.Value(u64) = .init(0),
    feeds: std.atomic.Value(u64) = .init(0),
    http_errors: std.atomic.Value(u64) = .init(0),
    net_errors: std.atomic.Value(u64) = .init(0),
    robots_blocked: std.atomic.Value(u64) = .init(0),
    skipped_type: std.atomic.Value(u64) = .init(0),
    hosts: std.atomic.Value(u64) = .init(0),
    hosts_dead: std.atomic.Value(u64) = .init(0),
    bytes: std.atomic.Value(u64) = .init(0),
};

const QueuedUrl = struct {
    url: []const u8, // canonical, owned by the host's arena
    depth: u8,
    is_feed: bool,
};

const Host = struct {
    name: []const u8, // host[:port]
    origin: []const u8, // scheme://host[:port]
    arena: std.heap.ArenaAllocator,
    queue: std.ArrayList(QueuedUrl) = .empty,
    head: usize = 0,
    seen: std.StringHashMapUnmanaged(void) = .{},
    robots: ?robots_mod.Robots = null,
    next_ok_ms: i64 = 0,
    delay_ms: u32,
    pages: u32 = 0,
    failures: u32 = 0,
    depth: u8,
    dead: bool = false,

    fn pending(h: *const Host) usize {
        return h.queue.items.len - h.head;
    }
};

const InboxItem = struct { url: []u8, depth: u8, is_feed: bool };

const Worker = struct {
    id: usize,
    crawler: *Crawler,
    hosts: std.StringHashMapUnmanaged(*Host) = .{},
    host_list: std.ArrayList(*Host) = .empty,
    rr: usize = 0,
    inbox_mutex: std.Thread.Mutex = .{},
    inbox: std.ArrayList(InboxItem) = .empty,
    idle: std.atomic.Value(bool) = .init(false),
    client: std.http.Client,
    body_buf: []u8,
};

pub const Crawler = struct {
    gpa: Allocator,
    cfg: Config,
    stats: Stats = .{},
    workers: []Worker,
    blocklist: std.StringHashMapUnmanaged(void) = .{},
    out_mutex: std.Thread.Mutex = .{},
    out_file: std.fs.File,
    out_writer: std.fs.File.Writer,
    out_buf: []u8,
    stop: std.atomic.Value(bool) = .init(false),
    start_ms: i64,
    done: std.StringHashMapUnmanaged(void) = .{},
    done_hosts: std.StringHashMapUnmanaged(u32) = .{},
    done_arena: std.heap.ArenaAllocator,
    proxy_arena: std.heap.ArenaAllocator,

    pub fn init(gpa: Allocator, cfg: Config) !*Crawler {
        const c = try gpa.create(Crawler);
        errdefer gpa.destroy(c);
        const file = try std.fs.cwd().createFile(cfg.out_path, .{ .truncate = true });
        const out_buf = try gpa.alloc(u8, 1 << 20);
        c.* = .{
            .gpa = gpa,
            .cfg = cfg,
            .workers = try gpa.alloc(Worker, cfg.workers),
            .out_file = file,
            .out_buf = out_buf,
            .out_writer = file.writer(out_buf),
            .start_ms = std.time.milliTimestamp(),
            .proxy_arena = std.heap.ArenaAllocator.init(gpa),
            .done_arena = std.heap.ArenaAllocator.init(gpa),
        };
        for (c.workers, 0..) |*w, i| {
            w.* = .{
                .id = i,
                .crawler = c,
                .client = .{ .allocator = gpa },
                .body_buf = try gpa.alloc(u8, cfg.max_body),
            };
            // Honour HTTPS_PROXY / HTTP_PROXY when set (e.g. sandboxed CI).
            w.client.initDefaultProxies(c.proxy_arena.allocator()) catch {};
        }
        if (cfg.blocklist_path) |p| try c.loadBlocklist(p);
        return c;
    }

    pub fn deinit(c: *Crawler) void {
        for (c.workers) |*w| {
            w.client.deinit();
            for (w.host_list.items) |h| {
                if (h.robots) |*r| r.deinit();
                h.arena.deinit();
                c.gpa.destroy(h);
            }
            w.host_list.deinit(c.gpa);
            w.hosts.deinit(c.gpa);
            for (w.inbox.items) |it| c.gpa.free(it.url);
            w.inbox.deinit(c.gpa);
            c.gpa.free(w.body_buf);
        }
        var kit = c.blocklist.keyIterator();
        while (kit.next()) |k| c.gpa.free(k.*);
        c.blocklist.deinit(c.gpa);
        c.gpa.free(c.workers);
        c.out_file.close();
        c.gpa.free(c.out_buf);
        c.proxy_arena.deinit();
        c.done.deinit(c.gpa);
        c.done_hosts.deinit(c.gpa);
        c.done_arena.deinit();
        c.gpa.destroy(c);
    }

    fn loadBlocklist(c: *Crawler, path: []const u8) !void {
        const data = try std.fs.cwd().readFileAlloc(c.gpa, path, 1 << 20);
        defer c.gpa.free(data);
        var it = std.mem.splitScalar(u8, data, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            try c.blocklist.put(c.gpa, try c.gpa.dupe(u8, line), {});
        }
    }

    /// Blocklist lines are exact hosts ("wordpress.com" blocks the platform's
    /// own pages and www., not its users' blogs) or "*.domain", which blocks
    /// the domain and every subdomain. Seed sites are never blocked.
    pub fn isBlocked(c: *const Crawler, host_port: []const u8) bool {
        const host = if (std.mem.indexOfScalar(u8, host_port, ':')) |p| host_port[0..p] else host_port;
        if (c.blocklist.contains(host)) return true;
        if (std.mem.startsWith(u8, host, "www.") and c.blocklist.contains(host[4..])) return true;
        var buf: [260]u8 = undefined;
        var h = host;
        while (true) {
            if (h.len + 2 <= buf.len) {
                buf[0] = '*';
                buf[1] = '.';
                @memcpy(buf[2 .. 2 + h.len], h);
                if (c.blocklist.contains(buf[0 .. 2 + h.len])) return true;
            }
            const dot = std.mem.indexOfScalar(u8, h, '.') orelse return false;
            h = h[dot + 1 ..];
        }
    }

    fn ownerOf(c: *const Crawler, host: []const u8) usize {
        return @intCast(std.hash.Wyhash.hash(17, host) % c.workers.len);
    }

    /// Hands a canonical URL to the worker that owns its host. Takes ownership of `u`.
    fn route(c: *Crawler, u: []u8, depth: u8, is_feed: bool) void {
        const w = &c.workers[c.ownerOf(url_mod.hostOf(u))];
        w.inbox_mutex.lock();
        defer w.inbox_mutex.unlock();
        w.inbox.append(c.gpa, .{ .url = u, .depth = depth, .is_feed = is_feed }) catch c.gpa.free(u);
    }

    pub fn loadSeeds(c: *Crawler) !usize {
        const data = try std.fs.cwd().readFileAlloc(c.gpa, c.cfg.seeds_path, 64 << 20);
        defer c.gpa.free(data);
        var it = std.mem.splitScalar(u8, data, '\n');
        var n: usize = 0;
        var sites: usize = 0;
        var last_host: []const u8 = "";
        var last_host_buf: [256]u8 = undefined;
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            const canon = url_mod.canonical(c.gpa, line) catch continue;
            const host = url_mod.hostOf(canon);
            if (!std.mem.eql(u8, host, last_host)) {
                sites += 1;
                if (c.cfg.seed_limit != 0 and sites > c.cfg.seed_limit) {
                    c.gpa.free(canon);
                    break;
                }
                const l = @min(host.len, last_host_buf.len);
                @memcpy(last_host_buf[0..l], host[0..l]);
                last_host = last_host_buf[0..l];
            }
            c.route(canon, 0, looksLikeFeedUrl(canon));
            n += 1;
        }
        return n;
    }

    /// Loads earlier page files (see Config.skip_paths). Returns pages loaded.
    pub fn loadSkip(c: *Crawler) !usize {
        const Rec = struct {
            url: []const u8,
            final_url: ?[]const u8 = null,
            host: []const u8 = "",
            depth: u8 = 0,
            outlinks: []const []const u8 = &.{},
        };
        const da = c.done_arena.allocator();
        const buf = try c.gpa.alloc(u8, 32 << 20);
        defer c.gpa.free(buf);
        var scratch = std.heap.ArenaAllocator.init(c.gpa);
        defer scratch.deinit();
        var n: usize = 0;
        for (c.cfg.skip_paths) |path| {
            const f = std.fs.cwd().openFile(path, .{}) catch continue;
            defer f.close();
            var fr = f.reader(buf);
            while (fr.interface.takeDelimiter('\n') catch null) |line| {
                _ = scratch.reset(.retain_capacity);
                const r = std.json.parseFromSliceLeaky(Rec, scratch.allocator(), line, .{ .ignore_unknown_fields = true }) catch continue;
                n += 1;
                try c.done.put(c.gpa, try da.dupe(u8, r.url), {});
                if (r.final_url) |fu| try c.done.put(c.gpa, try da.dupe(u8, fu), {});
                const gop = try c.done_hosts.getOrPut(c.gpa, url_mod.hostOf(r.url));
                if (!gop.found_existing) {
                    gop.key_ptr.* = try da.dupe(u8, url_mod.hostOf(r.url));
                    gop.value_ptr.* = 0;
                }
                gop.value_ptr.* += 1;
                for (r.outlinks) |l| {
                    const lh = url_mod.hostOf(l);
                    if (std.mem.eql(u8, lh, url_mod.hostOf(r.url))) {
                        c.route(c.gpa.dupe(u8, l) catch continue, r.depth, false);
                    } else if (r.depth + 1 <= c.cfg.max_new_host_depth) {
                        const scheme_end = std.mem.indexOf(u8, l, "://") orelse continue;
                        const home = std.fmt.allocPrint(c.gpa, "{s}/", .{l[0 .. scheme_end + 3 + lh.len]}) catch continue;
                        c.route(home, r.depth + 1, false);
                    }
                }
            }
        }
        return n;
    }

    fn elapsedMs(c: *const Crawler) i64 {
        return std.time.milliTimestamp() - c.start_ms;
    }

    fn writeRecord(c: *Crawler, line: []const u8) void {
        c.out_mutex.lock();
        defer c.out_mutex.unlock();
        c.out_writer.interface.writeAll(line) catch |e| log.err("write failed: {}", .{e});
    }

    pub fn run(c: *Crawler) !void {
        const threads = try c.gpa.alloc(std.Thread, c.workers.len);
        defer c.gpa.free(threads);
        for (c.workers, 0..) |*w, i| threads[i] = try std.Thread.spawn(.{ .stack_size = 8 << 20 }, workerMain, .{w});

        var last_report: i64 = 0;
        var idle_since: ?i64 = null;
        while (true) {
            std.Thread.sleep(250 * std.time.ns_per_ms);
            const now = c.elapsedMs();
            if (now - last_report >= 10_000) {
                last_report = now;
                c.report();
                // Flush so a crash loses at most ten seconds of pages.
                c.out_mutex.lock();
                c.out_writer.interface.flush() catch {};
                c.out_mutex.unlock();
            }
            const pages = c.stats.pages_ok.load(.monotonic);
            if (pages >= c.cfg.max_pages or @as(u64, @intCast(@divTrunc(now, 1000))) >= c.cfg.time_budget_s) break;
            var all_idle = true;
            for (c.workers) |*w| {
                if (!w.idle.load(.monotonic)) all_idle = false;
            }
            if (all_idle) {
                if (idle_since == null) idle_since = now;
                if (now - idle_since.? > 5_000) break;
            } else idle_since = null;
        }
        c.stop.store(true, .monotonic);
        // Workers notice `stop` between requests; a request stuck in a TLS
        // handshake cannot be interrupted, so wait a bounded time.
        const deadline = std.time.milliTimestamp() + @as(i64, c.cfg.timeout_s) * 2000 + 5000;
        var joined: usize = 0;
        for (threads, 0..) |t, i| {
            while (c.workers[i].idle.load(.monotonic) == false and std.time.milliTimestamp() < deadline) std.Thread.sleep(50 * std.time.ns_per_ms);
            if (c.workers[i].idle.load(.monotonic)) {
                t.join();
                joined += 1;
            } else t.detach();
        }
        c.out_mutex.lock();
        c.out_writer.interface.flush() catch {};
        c.out_mutex.unlock();
        c.report();
        if (joined < threads.len) log.warn("{d} workers were stuck in network calls at shutdown", .{threads.len - joined});
    }

    pub fn report(c: *Crawler) void {
        const s = &c.stats;
        std.debug.print("[{d:>5}s] requests={d} pages={d} feeds={d} hosts={d} dead={d} http_err={d} net_err={d} robots_blocked={d} skipped_type={d} MB={d}\n", .{
            @as(u64, @intCast(@divTrunc(c.elapsedMs(), 1000))),
            s.requests.load(.monotonic),
            s.pages_ok.load(.monotonic),
            s.feeds.load(.monotonic),
            s.hosts.load(.monotonic),
            s.hosts_dead.load(.monotonic),
            s.http_errors.load(.monotonic),
            s.net_errors.load(.monotonic),
            s.robots_blocked.load(.monotonic),
            s.skipped_type.load(.monotonic),
            s.bytes.load(.monotonic) >> 20,
        });
    }
};

/// URLs not worth fetching for a text search engine.
pub fn skipUrl(u: []const u8) bool {
    if (u.len > 300) return true;
    const path = url_mod.pathQueryOf(u);
    const bad_ext = [_][]const u8{ ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".bmp", ".tif", ".pdf", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".mp3", ".mp4", ".m4a", ".ogg", ".wav", ".flac", ".webm", ".mov", ".avi", ".mkv", ".css", ".js", ".json", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".exe", ".dmg", ".iso", ".apk", ".deb", ".rpm", ".epub", ".mobi", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv", ".txt", ".asc", ".sig", ".bin", ".wasm" };
    const path_only = if (std.mem.indexOfScalar(u8, path, '?')) |q| path[0..q] else path;
    for (bad_ext) |e| if (std.ascii.endsWithIgnoreCase(path_only, e)) return true;
    const bad_parts = [_][]const u8{ "/tag/", "/tags/", "/category/", "/categories/", "/page/", "/wp-login", "/wp-admin", "/wp-json", "/cdn-cgi/", "/xmlrpc", "replytocom=", "/comment-page-", "/trackback", "/login", "/signup", "/register", "/cart", "/checkout", "/search", "/share", "/print/", "?share=", "&share=", "/amp/", "/embed/", "/attachment/", "/author/", "/calendar/", "action=", "/archive/20", "/archives/20", "?p=", "/feed/atom" };
    for (bad_parts) |p| if (std.ascii.indexOfIgnoreCase(path, p) != null) return true;
    // Query strings with many parameters are usually faceted listings.
    if (std.mem.indexOfScalar(u8, path, '?')) |q| {
        if (std.mem.count(u8, path[q..], "&") >= 2) return true;
    }
    return false;
}

pub fn looksLikeFeedUrl(u: []const u8) bool {
    const path = url_mod.pathQueryOf(u);
    const marks = [_][]const u8{ "/feed", "/rss", "/atom", ".xml", ".rss", ".atom", "/index.xml", "format=rss", "feed=rss" };
    for (marks) |m| if (std.ascii.indexOfIgnoreCase(path, m) != null) return true;
    return false;
}

/// Extracts item links from an RSS or Atom document.
pub fn feedLinks(arena: Allocator, body: []const u8, out: *std.ArrayList([]const u8)) !void {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, body, i, "<link")) |p| {
        const after = p + 5;
        if (after >= body.len) break;
        const c = body[after];
        if (c != '>' and c != ' ' and c != '/' and c != '\t' and c != '\n') {
            i = after;
            continue;
        }
        const gt = std.mem.indexOfScalarPos(u8, body, after, '>') orelse break;
        const attrs = body[after..gt];
        if (std.mem.indexOf(u8, attrs, "href=")) |h| {
            // Atom: <link rel="alternate" href="..."/>; skip self/hub/edit links.
            const rel_self = std.mem.indexOf(u8, attrs, "rel=\"self\"") != null or
                std.mem.indexOf(u8, attrs, "rel=\"hub\"") != null or
                std.mem.indexOf(u8, attrs, "rel=\"edit\"") != null or
                std.mem.indexOf(u8, attrs, "rel=\"replies\"") != null or
                std.mem.indexOf(u8, attrs, "rel='self'") != null;
            if (!rel_self and h + 6 < attrs.len) {
                const q = attrs[h + 5];
                if (q == '"' or q == '\'') {
                    if (std.mem.indexOfScalarPos(u8, attrs, h + 6, q)) |e| {
                        try out.append(arena, try arena.dupe(u8, std.mem.trim(u8, attrs[h + 6 .. e], " \t\r\n")));
                    }
                }
            }
            i = gt + 1;
            continue;
        }
        if (attrs.len > 0 and attrs[attrs.len - 1] == '/') {
            i = gt + 1;
            continue;
        }
        // RSS: <link>https://...</link>, possibly wrapped in CDATA.
        const end = std.mem.indexOfPos(u8, body, gt, "</link>") orelse break;
        var inner = std.mem.trim(u8, body[gt + 1 .. end], " \t\r\n");
        if (std.mem.startsWith(u8, inner, "<![CDATA[") and std.mem.endsWith(u8, inner, "]]>")) inner = inner[9 .. inner.len - 3];
        if (inner.len > 0) try out.append(arena, try arena.dupe(u8, inner));
        i = end + 7;
    }
}

fn isFeedBody(content_type: []const u8, body: []const u8) bool {
    if (std.ascii.indexOfIgnoreCase(content_type, "rss") != null or std.ascii.indexOfIgnoreCase(content_type, "atom") != null) return true;
    const head = body[0..@min(body.len, 512)];
    return (std.mem.indexOf(u8, head, "<rss") != null or std.mem.indexOf(u8, head, "<feed") != null or std.mem.indexOf(u8, head, "<rdf:RDF") != null);
}

/// Copies `s` replacing invalid UTF-8 and control bytes; latin1 input is
/// transcoded when `latin1` is set.
fn sanitize(a: Allocator, s: []const u8, latin1: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.ensureTotalCapacity(a, s.len + s.len / 8);
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
            if (c >= 0x20 or c == '\n' or c == '\t') try out.append(a, c) else try out.append(a, ' ');
            i += 1;
            continue;
        }
        if (latin1) {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(c, &buf) catch unreachable;
            try out.appendSlice(a, buf[0..n]);
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(c) catch {
            i += 1;
            continue;
        };
        if (i + len > s.len) break;
        if (std.unicode.utf8ValidateSlice(s[i .. i + len])) try out.appendSlice(a, s[i .. i + len]);
        i += len;
    }
    return out.items;
}

/// Longest prefix of `s` that is valid UTF-8.
pub fn validUtf8Prefix(s: []const u8) []const u8 {
    if (std.unicode.utf8ValidateSlice(s)) return s;
    var i: usize = 0;
    while (i < s.len) {
        const l = std.unicode.utf8ByteSequenceLength(s[i]) catch break;
        if (i + l > s.len or !std.unicode.utf8ValidateSlice(s[i .. i + l])) break;
        i += l;
    }
    return s[0..i];
}

const FetchResult = struct {
    status: u16,
    final_url: []const u8,
    content_type: []const u8,
    body: []const u8,
};

fn setTimeouts(fd: std.posix.socket_t, secs: u32) void {
    const tv = std.posix.timeval{ .sec = @intCast(secs), .usec = 0 };
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&tv)) catch {};
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&tv)) catch {};
}

fn fetch(w: *Worker, arena: Allocator, target: []const u8, accept_feed: bool) !FetchResult {
    const cfg = &w.crawler.cfg;
    const uri = try std.Uri.parse(target);
    var req = try w.client.request(.GET, uri, .{
        // Ask for uncompressed bodies: Zig 0.15.2's flate decompressor can
        // panic on some gzip streams when read through the HTTP body reader.
        .headers = .{ .user_agent = .{ .override = cfg.user_agent }, .accept_encoding = .{ .override = "identity" } },
        .extra_headers = &.{.{ .name = "accept", .value = "text/html,application/xhtml+xml,application/rss+xml,application/atom+xml,application/xml;q=0.9,*/*;q=0.1" }},
        .redirect_behavior = .init(4),
    });
    // Request.deinit drains any unread body so the connection can be reused,
    // and in Zig 0.15.2 that drain can hit an assertion (for example after
    // receiveHead fails mid-redirect). Unless we read the whole body
    // ourselves, mark the connection as closing, which skips the drain.
    var body_consumed = false;
    defer {
        if (!body_consumed) {
            if (req.connection) |c| c.closing = true;
        }
        req.deinit();
    }
    if (req.connection) |conn| setTimeouts(conn.stream_reader.getStream().handle, cfg.timeout_s);
    _ = w.crawler.stats.requests.fetchAdd(1, .monotonic);
    try req.sendBodiless();
    var redirect_buf: [4096]u8 = undefined;
    var response = try req.receiveHead(&redirect_buf);
    if (req.connection) |conn| setTimeouts(conn.stream_reader.getStream().handle, cfg.timeout_s);
    const status: u16 = @intFromEnum(response.head.status);
    const ct = try arena.dupe(u8, response.head.content_type orelse "");
    const final_url = try std.fmt.allocPrint(arena, "{f}", .{req.uri});
    // Whenever we leave a body unread, close the connection instead of letting
    // Request.deinit drain it: in Zig 0.15.2 that drain path can hit an
    // assertion when the body reader was never set up.
    const conn = req.connection.?;
    if (status != 200) {
        conn.closing = true;
        return .{ .status = status, .final_url = final_url, .content_type = ct, .body = "" };
    }

    const is_html = ct.len == 0 or std.ascii.indexOfIgnoreCase(ct, "html") != null;
    const is_xml = std.ascii.indexOfIgnoreCase(ct, "xml") != null or std.ascii.indexOfIgnoreCase(ct, "rss") != null or std.ascii.indexOfIgnoreCase(ct, "atom") != null;
    const is_text = std.ascii.indexOfIgnoreCase(ct, "text/plain") != null;
    if (!(is_html or (accept_feed and (is_xml or is_text)))) {
        conn.closing = true;
        return .{ .status = 0, .final_url = final_url, .content_type = ct, .body = "" };
    }
    if (response.head.content_encoding != .identity) {
        // Sent compressed although we asked for identity: skip rather than risk it.
        conn.closing = true;
        return .{ .status = 0, .final_url = final_url, .content_type = ct, .body = "" };
    }
    var transfer_buf: [64]u8 = undefined;
    const reader = response.reader(&transfer_buf);
    // readSliceShort fills the buffer or stops at end of stream; calling it
    // again after the end would read a finished body, so call it once.
    // Bodies longer than max_body are truncated.
    const total = reader.readSliceShort(w.body_buf) catch |e| {
        conn.closing = true;
        return e;
    };
    if (total < w.body_buf.len) body_consumed = true; // else truncated: close, do not drain
    _ = w.crawler.stats.bytes.fetchAdd(total, .monotonic);
    return .{ .status = status, .final_url = final_url, .content_type = ct, .body = w.body_buf[0..total] };
}

fn workerMain(w: *Worker) void {
    workerLoop(w) catch |e| log.err("worker {d} stopped: {}", .{ w.id, e });
    w.idle.store(true, .monotonic);
}

fn drainInbox(w: *Worker) !void {
    const c = w.crawler;
    w.inbox_mutex.lock();
    const items = try w.inbox.toOwnedSlice(c.gpa);
    w.inbox_mutex.unlock();
    defer c.gpa.free(items);
    for (items) |it| {
        defer c.gpa.free(it.url);
        const host_name = url_mod.hostOf(it.url);
        const host = w.hosts.get(host_name) orelse blk: {
            if (it.depth > c.cfg.max_new_host_depth) continue;
            if (it.depth > 0 and c.isBlocked(host_name)) continue;
            if (c.stats.hosts.load(.monotonic) >= c.cfg.max_hosts) continue;
            _ = c.stats.hosts.fetchAdd(1, .monotonic);
            const h = try c.gpa.create(Host);
            h.* = .{
                .name = undefined,
                .origin = undefined,
                .arena = std.heap.ArenaAllocator.init(c.gpa),
                .delay_ms = c.cfg.min_delay_ms,
                .depth = it.depth,
            };
            const ha = h.arena.allocator();
            h.name = try ha.dupe(u8, host_name);
            h.pages = c.done_hosts.get(host_name) orelse 0;
            const scheme_end = std.mem.indexOf(u8, it.url, "://").?;
            h.origin = try std.fmt.allocPrint(ha, "{s}://{s}", .{ it.url[0..scheme_end], host_name });
            try w.hosts.put(c.gpa, h.name, h);
            try w.host_list.append(c.gpa, h);
            break :blk h;
        };
        try enqueue(w, host, it.url, it.depth, it.is_feed);
    }
}

fn enqueue(w: *Worker, h: *Host, u: []const u8, depth: u8, is_feed: bool) !void {
    if (h.dead) return;
    if (h.seen.contains(u)) return;
    if (w.crawler.done.contains(u)) return;
    const limit = capFor(&w.crawler.cfg, h);
    if (h.pages + @as(u32, @intCast(@min(h.pending(), std.math.maxInt(u32)))) >= limit * 3) return;
    if (!is_feed and skipUrl(u)) return;
    const ha = h.arena.allocator();
    const owned = try ha.dupe(u8, u);
    try h.seen.put(ha, owned, {});
    const item: QueuedUrl = .{ .url = owned, .depth = depth, .is_feed = is_feed };
    if (is_feed) {
        // Feeds first: they list the site's recent posts.
        try h.queue.insert(ha, h.head, item);
    } else {
        try h.queue.append(ha, item);
    }
}

/// Seed sites get the full page budget. Sites found through links get half,
/// and are dropped if their first page looks commercial (see processUrl).
fn capFor(cfg: *const Config, h: *const Host) u32 {
    return if (h.depth == 0) cfg.max_pages_per_host else @max(2, cfg.max_pages_per_host / 2);
}

fn pickHost(w: *Worker, now: i64) ?*Host {
    const n = w.host_list.items.len;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const idx = (w.rr + i) % n;
        const h = w.host_list.items[idx];
        if (h.dead or h.pending() == 0) continue;
        if (h.next_ok_ms > now) continue;
        if (h.pages >= capFor(&w.crawler.cfg, h)) continue;
        w.rr = idx + 1;
        return h;
    }
    return null;
}

fn retire(w: *Worker, h: *Host) void {
    if (!h.dead) _ = w.crawler.stats.hosts_dead.fetchAdd(1, .monotonic);
    h.dead = true;
    h.queue.clearRetainingCapacity();
    h.head = 0;
}

fn fetchRobots(w: *Worker, h: *Host, arena: Allocator) void {
    const c = w.crawler;
    const robots_url = std.fmt.allocPrint(arena, "{s}/robots.txt", .{h.origin}) catch return;
    const res = fetch(w, arena, robots_url, true) catch {
        _ = c.stats.net_errors.fetchAdd(1, .monotonic);
        retire(w, h); // unreachable: treat as fully disallowed
        return;
    };
    if (res.status == 200) {
        h.robots = robots_mod.parse(c.gpa, res.body, c.cfg.robots_token) catch robots_mod.Robots.allowAll(c.gpa);
    } else if (res.status >= 500) {
        retire(w, h);
        return;
    } else {
        h.robots = robots_mod.Robots.allowAll(c.gpa);
    }
    if (h.robots.?.crawl_delay_ms) |d| {
        if (d > c.cfg.max_delay_ms) {
            retire(w, h);
            return;
        }
        h.delay_ms = @max(h.delay_ms, d);
    }
}

fn workerLoop(w: *Worker) !void {
    const c = w.crawler;
    var page_arena = std.heap.ArenaAllocator.init(c.gpa);
    defer page_arena.deinit();
    var idle_rounds: u32 = 0;
    while (!c.stop.load(.monotonic)) {
        try drainInbox(w);
        const now = c.elapsedMs();
        const h = pickHost(w, now) orelse {
            idle_rounds += 1;
            // Idle means: nothing queued anywhere we own and nothing in the inbox.
            var has_work = false;
            for (w.host_list.items) |hh| {
                if (!hh.dead and hh.pending() > 0 and hh.pages < capFor(&c.cfg, hh)) {
                    has_work = true;
                    break;
                }
            }
            w.inbox_mutex.lock();
            if (w.inbox.items.len > 0) has_work = true;
            w.inbox_mutex.unlock();
            w.idle.store(!has_work, .monotonic);
            std.Thread.sleep(@as(u64, if (idle_rounds > 10) 50 else 10) * std.time.ns_per_ms);
            continue;
        };
        idle_rounds = 0;
        w.idle.store(false, .monotonic);
        _ = page_arena.reset(.retain_capacity);
        const arena = page_arena.allocator();

        h.next_ok_ms = now + h.delay_ms;
        if (h.robots == null) {
            fetchRobots(w, h, arena);
            h.next_ok_ms = c.elapsedMs() + h.delay_ms;
            continue;
        }
        const item = h.queue.items[h.head];
        h.head += 1;
        const path = url_mod.pathQueryOf(item.url);
        if (!h.robots.?.isAllowed(path)) {
            _ = c.stats.robots_blocked.fetchAdd(1, .monotonic);
            h.next_ok_ms = now; // no request made
            continue;
        }
        processUrl(w, h, item, arena) catch |e| {
            _ = c.stats.net_errors.fetchAdd(1, .monotonic);
            h.failures += 1;
            log.debug("{s}: {}", .{ item.url, e });
            if (h.failures >= 4 and h.pages == 0) retire(w, h);
            if (h.failures >= 10) retire(w, h);
        };
        h.next_ok_ms = c.elapsedMs() + h.delay_ms;
    }
    w.idle.store(true, .monotonic);
}

fn processUrl(w: *Worker, h: *Host, item: QueuedUrl, arena: Allocator) !void {
    const c = w.crawler;
    const res = try fetch(w, arena, item.url, item.is_feed);
    if (res.status == 429 or res.status == 503) {
        _ = c.stats.http_errors.fetchAdd(1, .monotonic);
        h.delay_ms = @min(h.delay_ms * 2, c.cfg.max_delay_ms);
        h.failures += 1;
        if (h.failures >= 6) retire(w, h);
        return;
    }
    if (res.status == 0) {
        _ = c.stats.skipped_type.fetchAdd(1, .monotonic);
        return;
    }
    if (res.status != 200) {
        _ = c.stats.http_errors.fetchAdd(1, .monotonic);
        return;
    }
    const final = url_mod.canonical(arena, res.final_url) catch item.url;

    if (isFeedBody(res.content_type, res.body)) {
        _ = c.stats.feeds.fetchAdd(1, .monotonic);
        var links: std.ArrayList([]const u8) = .empty;
        try feedLinks(arena, res.body, &links);
        for (links.items) |l| {
            const abs = url_mod.resolve(c.gpa, final, l) catch continue;
            followLink(w, h, abs, item.depth, false);
        }
        return;
    }
    if (item.is_feed and std.ascii.indexOfIgnoreCase(res.content_type, "html") == null) return;

    h.pages += 1;
    const latin1 = std.ascii.indexOfIgnoreCase(res.content_type, "iso-8859-1") != null or
        std.ascii.indexOfIgnoreCase(res.content_type, "windows-1252") != null or
        std.ascii.indexOfIgnoreCase(res.content_type, "latin1") != null;
    const clean = try sanitize(arena, res.body, latin1);
    var page = try html.parse(arena, clean, .{});
    const report = try spam.score(arena, &page);
    const fp = simhash.fingerprint(page.text);

    // Outlinks: resolve against <base href> when present.
    const base = if (page.base_href.len > 0) (url_mod.resolve(arena, final, page.base_href) catch final) else final;
    var outlinks: std.ArrayList([]const u8) = .empty;
    // A site reached through a link whose first page is flagged is not small web: stop there.
    const reject_site = h.depth > 0 and h.pages == 1 and spam.isSpam(report);
    if (reject_site) retire(w, h);
    if (!page.nofollow and !reject_site) {
        for (page.links) |l| {
            if (l.nofollow) continue;
            const abs = url_mod.resolve(c.gpa, base, l.href) catch continue;
            if (outlinks.items.len < c.cfg.max_outlinks) outlinks.append(arena, arena.dupe(u8, abs) catch continue) catch {};
            followLink(w, h, abs, item.depth, false);
        }
    }

    // Truncation can cut a multi-byte character; JSON strings must be valid UTF-8.
    page.title = validUtf8Prefix(page.title);
    page.description = validUtf8Prefix(page.description);
    page.lang = validUtf8Prefix(page.lang);
    page.canonical = validUtf8Prefix(page.canonical);
    page.text = validUtf8Prefix(page.text);

    // Serialize one JSON line.
    var aw: std.Io.Writer.Allocating = .init(arena);
    var js: std.json.Stringify = .{ .writer = &aw.writer, .options = .{} };
    try js.beginObject();
    try js.objectField("url");
    try js.write(item.url);
    if (!std.mem.eql(u8, final, item.url)) {
        try js.objectField("final_url");
        try js.write(final);
    }
    try js.objectField("host");
    try js.write(url_mod.hostOf(final));
    try js.objectField("depth");
    try js.write(item.depth);
    try js.objectField("fetched_ms");
    try js.write(std.time.milliTimestamp());
    try js.objectField("title");
    try js.write(page.title);
    try js.objectField("description");
    try js.write(page.description);
    try js.objectField("lang");
    try js.write(page.lang);
    try js.objectField("canonical");
    try js.write(page.canonical);
    try js.objectField("noindex");
    try js.write(page.noindex);
    try js.objectField("words");
    try js.write(report.words);
    try js.objectField("spam");
    try js.write(report.score);
    try js.objectField("spam_reasons");
    try js.write(report.reasons);
    try js.objectField("simhash");
    var hexbuf: [16]u8 = undefined;
    try js.write(std.fmt.bufPrint(&hexbuf, "{x:0>16}", .{fp}) catch unreachable);
    try js.objectField("text");
    try js.write(page.text);
    try js.objectField("outlinks");
    try js.write(outlinks.items);
    try js.endObject();
    try aw.writer.writeByte('\n');
    c.writeRecord(aw.written());
    _ = c.stats.pages_ok.fetchAdd(1, .monotonic);
}

/// Queues a discovered link. Takes ownership of `abs` (allocated with gpa).
fn followLink(w: *Worker, h: *Host, abs: []u8, depth: u8, is_feed: bool) void {
    const c = w.crawler;
    const host = url_mod.hostOf(abs);
    if (std.mem.eql(u8, host, h.name)) {
        defer c.gpa.free(abs);
        enqueue(w, h, abs, depth, is_feed) catch {};
        return;
    }
    if (depth + 1 > c.cfg.max_new_host_depth or c.isBlocked(host)) {
        c.gpa.free(abs);
        return;
    }
    // Only the home page of a new site: let the site's own links take it from there.
    const home = std.fmt.allocPrint(c.gpa, "{s}/", .{abs[0 .. (std.mem.indexOf(u8, abs, "://").? + 3 + host.len)]}) catch {
        c.gpa.free(abs);
        return;
    };
    c.gpa.free(abs);
    c.route(home, depth + 1, false);
}

const testing = std.testing;

test "blocklist matching" {
    var c: Crawler = undefined;
    c.blocklist = .{};
    defer c.blocklist.deinit(testing.allocator);
    try c.blocklist.put(testing.allocator, "wordpress.com", {});
    try c.blocklist.put(testing.allocator, "*.youtube.com", {});
    try testing.expect(c.isBlocked("wordpress.com"));
    try testing.expect(c.isBlocked("www.wordpress.com"));
    try testing.expect(!c.isBlocked("alice.wordpress.com"));
    try testing.expect(c.isBlocked("youtube.com"));
    try testing.expect(c.isBlocked("m.youtube.com:443"));
    try testing.expect(!c.isBlocked("notyoutube.com"));
}

test "skip and feed url heuristics" {
    try testing.expect(skipUrl("https://a.org/img/cat.JPG"));
    try testing.expect(skipUrl("https://a.org/tag/zig/"));
    try testing.expect(skipUrl("https://a.org/x?a=1&b=2&c=3"));
    try testing.expect(!skipUrl("https://a.org/posts/2024/hello-world/"));
    try testing.expect(looksLikeFeedUrl("https://a.org/index.xml"));
    try testing.expect(looksLikeFeedUrl("https://a.org/feed/"));
    try testing.expect(!looksLikeFeedUrl("https://a.org/about/"));
}

test "feed link extraction" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var links: std.ArrayList([]const u8) = .empty;
    try feedLinks(a,
        \\<?xml version="1.0"?><rss><channel><link>https://b.org/</link>
        \\<item><link>https://b.org/post-1</link></item>
        \\<item><link><![CDATA[https://b.org/post-2]]></link></item></channel></rss>
    , &links);
    try testing.expectEqual(@as(usize, 3), links.items.len);
    try testing.expectEqualStrings("https://b.org/post-2", links.items[2]);
    links.clearRetainingCapacity();
    try feedLinks(a,
        \\<feed xmlns="http://www.w3.org/2005/Atom"><link rel="self" href="https://c.org/atom.xml"/>
        \\<entry><link rel="alternate" href="https://c.org/notes/1"/></entry>
        \\<entry><link href='https://c.org/notes/2'/></entry></feed>
    , &links);
    try testing.expectEqual(@as(usize, 2), links.items.len);
    try testing.expectEqualStrings("https://c.org/notes/1", links.items[0]);
}

test "valid utf8 prefix" {
    try testing.expectEqualStrings("caf", validUtf8Prefix("caf\xc3"));
    try testing.expectEqualStrings("café", validUtf8Prefix("café"));
}

test "sanitize transcodes latin1 and drops bad utf8" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const out = try sanitize(arena.allocator(), "caf\xe9", true);
    try testing.expectEqualStrings("café", out);
    const out2 = try sanitize(arena.allocator(), "ok\xff\xfe!", false);
    try testing.expectEqualStrings("ok!", out2);
}
