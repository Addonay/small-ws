//! Builds the index file from crawled pages.
//!
//! Filtering, in order: robots "noindex" pages, thin pages (< 50 words), pages
//! the spam score flags, every page of a host where most pages are flagged,
//! exact duplicate URLs, then near duplicates by SimHash (<= 3 bits apart).
const std = @import("std");
const fmt = @import("index_format.zig");
const tokenizer = @import("tokenizer.zig");
const simhash = @import("simhash.zig");
const spam = @import("spam.zig");
const varint = @import("varint.zig");
const main = @import("main.zig");

const Allocator = std.mem.Allocator;

pub const title_weight: f32 = 3.0;
const max_body_tokens = 4000;
const stored_text_bytes = 6000;

const PageIn = struct {
    url: []const u8,
    final_url: ?[]const u8 = null,
    host: []const u8 = "",
    depth: u8 = 0,
    title: []const u8 = "",
    description: []const u8 = "",
    lang: []const u8 = "",
    noindex: bool = false,
    words: u32 = 0,
    spam: u32 = 0,
    simhash: []const u8 = "0",
    text: []const u8 = "",
    outlinks: []const []const u8 = &.{},
};

const Doc = struct {
    url: []const u8, // as fetched (key into embeddings)
    shown_url: []const u8, // final URL after redirects
    host: []const u8,
    title: []const u8,
    description: []const u8,
    text: []const u8,
    simhash: u64,
    depth: u8,
    spam_flag: bool,
    inlinks: u32 = 0,
};

const Posting = packed struct { doc: u32, tf_body: u16, tf_title: u16 };

pub const Stats = struct {
    read: usize = 0,
    noindex: usize = 0,
    thin: usize = 0,
    spam: usize = 0,
    spam_hosts: usize = 0,
    spam_host_pages: usize = 0,
    dup_url: usize = 0,
    near_dup: usize = 0,
    bad_json: usize = 0,
    kept: usize = 0,
    with_embedding: usize = 0,
};

pub fn cmd(gpa: Allocator, args: *main.Args) !void {
    var pages: std.ArrayList([]const u8) = .empty;
    defer pages.deinit(gpa);
    var out: ?[]const u8 = null;
    var emb_dirs: std.ArrayList([]const u8) = .empty;
    defer emb_dirs.deinit(gpa);
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--pages")) {
            try pages.append(gpa, args.value(a));
        } else if (std.mem.eql(u8, a, "--out")) {
            out = args.value(a);
        } else if (std.mem.eql(u8, a, "--emb")) {
            try emb_dirs.append(gpa, args.value(a));
        } else main.fatal("unknown flag {s}", .{a});
    }
    if (pages.items.len == 0 or out == null) main.fatal("index needs --pages and --out", .{});
    const t0 = std.time.milliTimestamp();
    const stats = try build(gpa, pages.items, out.?, emb_dirs.items);
    std.debug.print(
        \\read {d} pages: kept {d}
        \\  dropped: noindex {d}, thin {d}, spam {d}, spam-host pages {d} ({d} hosts), duplicate url {d}, near-duplicate {d}, bad json {d}
        \\  embeddings attached: {d}
        \\  built in {d} ms
        \\
    , .{ stats.read, stats.kept, stats.noindex, stats.thin, stats.spam, stats.spam_host_pages, stats.spam_hosts, stats.dup_url, stats.near_dup, stats.bad_json, stats.with_embedding, std.time.milliTimestamp() - t0 });
}

fn parseHex(s: []const u8) u64 {
    return std.fmt.parseInt(u64, s, 16) catch 0;
}

pub fn build(gpa: Allocator, page_paths: []const []const u8, out_path: []const u8, emb_dirs: []const []const u8) !Stats {
    var stats: Stats = .{};
    var store = std.heap.ArenaAllocator.init(gpa);
    defer store.deinit();
    const sa = store.allocator();

    var docs: std.ArrayList(Doc) = .empty;
    defer docs.deinit(gpa);
    var seen_urls: std.StringHashMapUnmanaged(void) = .{};
    defer seen_urls.deinit(gpa);
    // Cross-host link counts: target URL -> number of distinct linking hosts (approx: links).
    var inlinks: std.StringHashMapUnmanaged(u32) = .{};
    defer inlinks.deinit(gpa);
    // host -> (pages, flagged)
    var host_counts: std.StringHashMapUnmanaged([2]u32) = .{};
    defer host_counts.deinit(gpa);

    const line_buf = try gpa.alloc(u8, 32 << 20);
    defer gpa.free(line_buf);
    var scratch = std.heap.ArenaAllocator.init(gpa);
    defer scratch.deinit();

    for (page_paths) |path| {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        var fr = file.reader(line_buf);
        while (try fr.interface.takeDelimiter('\n')) |line| {
            if (line.len == 0) continue;
            stats.read += 1;
            _ = scratch.reset(.retain_capacity);
            const parsed = std.json.parseFromSliceLeaky(PageIn, scratch.allocator(), line, .{ .ignore_unknown_fields = true }) catch {
                stats.bad_json += 1;
                continue;
            };
            const p = parsed;
            const shown = p.final_url orelse p.url;
            // Count links from other hosts.
            for (p.outlinks) |l| {
                const lh = @import("url.zig").hostOf(l);
                if (std.mem.eql(u8, lh, p.host)) continue;
                const gop = try inlinks.getOrPut(gpa, l);
                if (!gop.found_existing) {
                    gop.key_ptr.* = try sa.dupe(u8, l);
                    gop.value_ptr.* = 0;
                }
                gop.value_ptr.* += 1;
            }
            const hc = try host_counts.getOrPut(gpa, p.host);
            if (!hc.found_existing) {
                hc.key_ptr.* = try sa.dupe(u8, p.host);
                hc.value_ptr.* = .{ 0, 0 };
            }
            hc.value_ptr.*[0] += 1;
            if (spam.isSpamAtDepth(p.spam, p.depth)) hc.value_ptr.*[1] += 1;

            if (p.noindex) {
                stats.noindex += 1;
                continue;
            }
            if (p.words < 50) {
                stats.thin += 1;
                continue;
            }
            if (seen_urls.contains(shown)) {
                stats.dup_url += 1;
                continue;
            }
            const shown_owned = try sa.dupe(u8, shown);
            try seen_urls.put(gpa, shown_owned, {});
            try docs.append(gpa, .{
                .url = if (p.final_url != null) try sa.dupe(u8, p.url) else shown_owned,
                .shown_url = shown_owned,
                .host = hc.key_ptr.*,
                .title = try sa.dupe(u8, p.title),
                .description = try sa.dupe(u8, p.description[0..@min(p.description.len, 400)]),
                .text = try sa.dupe(u8, p.text),
                .simhash = parseHex(p.simhash),
                .depth = p.depth,
                .spam_flag = spam.isSpamAtDepth(p.spam, p.depth),
            });
        }
    }

    // Spam: drop flagged pages, and whole hosts where most pages are flagged.
    var kept: std.ArrayList(Doc) = .empty;
    defer kept.deinit(gpa);
    {
        var hit = host_counts.iterator();
        while (hit.next()) |e| {
            if (e.value_ptr.*[0] >= 3 and e.value_ptr.*[1] * 2 > e.value_ptr.*[0]) stats.spam_hosts += 1;
        }
    }
    for (docs.items) |d| {
        const hc = host_counts.get(d.host).?;
        if (d.spam_flag) {
            stats.spam += 1;
            continue;
        }
        if (hc[0] >= 3 and hc[1] * 2 > hc[0]) {
            stats.spam_host_pages += 1;
            continue;
        }
        try kept.append(gpa, d);
    }

    // Stable order: by host, then shorter URLs first, so near-duplicate
    // detection keeps the canonical-looking page.
    std.mem.sort(Doc, kept.items, {}, struct {
        fn lt(_: void, a: Doc, b: Doc) bool {
            const o = std.mem.order(u8, a.host, b.host);
            if (o != .eq) return o == .lt;
            if (a.shown_url.len != b.shown_url.len) return a.shown_url.len < b.shown_url.len;
            return std.mem.order(u8, a.shown_url, b.shown_url) == .lt;
        }
    }.lt);
    const fps = try gpa.alloc(u64, kept.items.len);
    defer gpa.free(fps);
    for (kept.items, 0..) |d, i| fps[i] = d.simhash;
    const dups = try simhash.findDuplicates(gpa, fps, 3);
    defer gpa.free(dups);
    var final: std.ArrayList(Doc) = .empty;
    defer final.deinit(gpa);
    for (kept.items, 0..) |d, i| {
        if (dups[i] != null) {
            stats.near_dup += 1;
            continue;
        }
        var dd = d;
        dd.inlinks = inlinks.get(d.shown_url) orelse 0;
        if (!std.mem.eql(u8, d.url, d.shown_url)) dd.inlinks += inlinks.get(d.url) orelse 0;
        try final.append(gpa, dd);
    }
    stats.kept = final.items.len;
    stats.with_embedding = try write(gpa, final.items, out_path, emb_dirs);
    return stats;
}

fn write(gpa: Allocator, docs: []const Doc, out_path: []const u8, emb_dirs: []const []const u8) !usize {
    const n_docs: u32 = @intCast(docs.len);

    // 1. Postings in memory.
    var term_arena = std.heap.ArenaAllocator.init(gpa);
    defer term_arena.deinit();
    const ta = term_arena.allocator();
    var postings: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(Posting)) = .{};
    defer {
        var it = postings.valueIterator();
        while (it.next()) |l| l.deinit(gpa);
        postings.deinit(gpa);
    }
    const doc_len = try gpa.alloc(f32, docs.len);
    defer gpa.free(doc_len);
    var local: std.StringHashMapUnmanaged([2]u32) = .{};
    defer local.deinit(gpa);
    var local_arena = std.heap.ArenaAllocator.init(gpa);
    defer local_arena.deinit();
    var total_len: f64 = 0;
    for (docs, 0..) |d, doc_id| {
        local.clearRetainingCapacity();
        _ = local_arena.reset(.retain_capacity);
        const la = local_arena.allocator();
        var title_len: u32 = 0;
        var body_len: u32 = 0;
        var t = tokenizer.Tokenizer.init(d.title);
        while (t.next()) |term| {
            title_len += 1;
            const gop = try local.getOrPut(gpa, term);
            if (!gop.found_existing) {
                gop.key_ptr.* = try la.dupe(u8, term);
                gop.value_ptr.* = .{ 0, 0 };
            }
            gop.value_ptr.*[1] += 1;
        }
        // The description is written by the author as a summary: index it with the body.
        var bodies = [_][]const u8{ d.description, d.text };
        for (&bodies) |body| {
            var bt = tokenizer.Tokenizer.init(body);
            while (bt.next()) |term| {
                if (body_len >= max_body_tokens) break;
                body_len += 1;
                const gop = try local.getOrPut(gpa, term);
                if (!gop.found_existing) {
                    gop.key_ptr.* = try la.dupe(u8, term);
                    gop.value_ptr.* = .{ 0, 0 };
                }
                gop.value_ptr.*[0] += 1;
            }
        }
        const len = @as(f32, @floatFromInt(body_len)) + title_weight * @as(f32, @floatFromInt(title_len));
        doc_len[doc_id] = len;
        total_len += len;
        var it = local.iterator();
        while (it.next()) |e| {
            const gop = try postings.getOrPut(gpa, e.key_ptr.*);
            if (!gop.found_existing) {
                gop.key_ptr.* = try ta.dupe(u8, e.key_ptr.*);
                gop.value_ptr.* = .{};
            }
            try gop.value_ptr.append(gpa, .{
                .doc = @intCast(doc_id),
                .tf_body = @intCast(@min(e.value_ptr.*[0], 65535)),
                .tf_title = @intCast(@min(e.value_ptr.*[1], 65535)),
            });
        }
    }
    const avg_len: f32 = if (docs.len == 0) 1 else @floatCast(total_len / @as(f64, @floatFromInt(docs.len)));

    // 2. Sorted vocabulary.
    const terms = try gpa.alloc([]const u8, postings.count());
    defer gpa.free(terms);
    {
        var i: usize = 0;
        var kit = postings.keyIterator();
        while (kit.next()) |k| : (i += 1) terms[i] = k.*;
    }
    std.mem.sort([]const u8, terms, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    // 3. Static prior from links by other sites (log-scaled).
    var max_in: u32 = 1;
    for (docs) |d| max_in = @max(max_in, d.inlinks);
    const log_max = @log(1.0 + @as(f32, @floatFromInt(max_in)));

    // 4. Write.
    const file = try std.fs.cwd().createFile(out_path, .{ .truncate = true });
    defer file.close();
    const wbuf = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(wbuf);
    var fw = file.writer(wbuf);
    const w = &fw.interface;
    var pos: u64 = 0;
    var hdr: fmt.Header = std.mem.zeroes(fmt.Header);
    hdr.magic = fmt.magic.*;
    hdr.n_docs = n_docs;
    hdr.n_terms = @intCast(terms.len);
    hdr.avg_len = avg_len;
    hdr.title_weight = title_weight;

    const Pos = struct {
        fn pad(wr: *std.Io.Writer, p: *u64) !void {
            while (p.* % 8 != 0) {
                try wr.writeByte(0);
                p.* += 1;
            }
        }
        fn bytes(wr: *std.Io.Writer, p: *u64, b: []const u8) !void {
            try wr.writeAll(b);
            p.* += b.len;
        }
    };
    var zero_hdr: [fmt.header_size]u8 = @splat(0);
    try Pos.bytes(w, &pos, &zero_hdr);

    // Doc store.
    var store: std.ArrayList(u8) = .empty;
    defer store.deinit(gpa);
    const doc_offsets = try gpa.alloc(u64, docs.len + 1);
    defer gpa.free(doc_offsets);
    for (docs, 0..) |d, i| {
        doc_offsets[i] = store.items.len;
        const text = d.text[0..utf8Prefix(d.text, stored_text_bytes)];
        const fields = [_][]const u8{ d.shown_url, d.title, d.host, d.description, text };
        for (fields) |f| {
            try varint.put(&store, gpa, f.len);
            try store.appendSlice(gpa, f);
        }
    }
    doc_offsets[docs.len] = store.items.len;
    hdr.doc_offsets = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(doc_offsets));
    hdr.doc_store = pos;
    try Pos.bytes(w, &pos, store.items);
    try Pos.pad(w, &pos);
    hdr.doc_len = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(doc_len));
    const prior = try gpa.alloc(f32, docs.len);
    defer gpa.free(prior);
    for (docs, 0..) |d, i| prior[i] = @log(1.0 + @as(f32, @floatFromInt(d.inlinks))) / log_max;
    hdr.doc_prior = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(prior));
    try Pos.pad(w, &pos);

    // Vocabulary.
    const term_offsets = try gpa.alloc(u32, terms.len + 1);
    defer gpa.free(term_offsets);
    var tb: u32 = 0;
    for (terms, 0..) |t, i| {
        term_offsets[i] = tb;
        tb += @intCast(t.len);
    }
    term_offsets[terms.len] = tb;
    hdr.term_offsets = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(term_offsets));
    hdr.term_bytes = pos;
    for (terms) |t| try Pos.bytes(w, &pos, t);
    try Pos.pad(w, &pos);
    const dfs = try gpa.alloc(u32, terms.len);
    defer gpa.free(dfs);
    for (terms, 0..) |t, i| dfs[i] = @intCast(postings.get(t).?.items.len);
    hdr.term_df = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(dfs));
    try Pos.pad(w, &pos);

    // Postings: encode into memory first to learn offsets.
    var post: std.ArrayList(u8) = .empty;
    defer post.deinit(gpa);
    const post_offsets = try gpa.alloc(u64, terms.len + 1);
    defer gpa.free(post_offsets);
    var total_postings: u64 = 0;
    for (terms, 0..) |t, i| {
        post_offsets[i] = post.items.len;
        var prev: u32 = 0;
        for (postings.get(t).?.items, 0..) |p, j| {
            const delta = if (j == 0) p.doc else p.doc - prev;
            prev = p.doc;
            try varint.put(&post, gpa, delta);
            try varint.put(&post, gpa, p.tf_body);
            try varint.put(&post, gpa, p.tf_title);
        }
        total_postings += postings.get(t).?.items.len;
    }
    post_offsets[terms.len] = post.items.len;
    hdr.post_offsets = pos;
    try Pos.bytes(w, &pos, std.mem.sliceAsBytes(post_offsets));
    hdr.postings = pos;
    try Pos.bytes(w, &pos, post.items);
    try Pos.bytes(w, &pos, &[_]u8{0} ** 16); // slack so varint decoding never reads past the end
    try Pos.pad(w, &pos);
    hdr.total_postings = total_postings;

    // Embeddings, aligned to doc ids by URL.
    var with_emb: usize = 0;
    if (emb_dirs.len > 0) {
        with_emb = try writeEmbeddings(gpa, w, &pos, docs, emb_dirs, &hdr);
    }
    hdr.file_size = pos;
    try w.flush();
    try file.pwriteAll(std.mem.asBytes(&hdr), 0);
    return with_emb;
}

fn utf8Prefix(s: []const u8, max: usize) usize {
    if (s.len <= max) return s.len;
    var end = max;
    while (end > 0 and (s[end] & 0xC0) == 0x80) end -= 1;
    return end;
}

fn writeEmbeddings(gpa: Allocator, w: *std.Io.Writer, pos: *u64, docs: []const Doc, dirs: []const []const u8, hdr: *fmt.Header) !usize {
    const dim = 384;
    const Row = struct { data: []const u8 };
    var rows: std.StringHashMapUnmanaged(Row) = .{};
    defer rows.deinit(gpa);
    var blobs: std.ArrayList([]u8) = .empty;
    defer {
        for (blobs.items) |b| gpa.free(b);
        blobs.deinit(gpa);
    }
    for (dirs) |dir_path| {
        var d = try std.fs.cwd().openDir(dir_path, .{});
        defer d.close();
        const urls_data = try d.readFileAlloc(gpa, "emb_urls.txt", 1 << 30);
        try blobs.append(gpa, urls_data);
        const emb_data = try d.readFileAlloc(gpa, "emb.f16", 4 << 30);
        try blobs.append(gpa, emb_data);
        var it = std.mem.splitScalar(u8, urls_data, '\n');
        var r: usize = 0;
        while (it.next()) |u| {
            if (u.len == 0) continue;
            if ((r + 1) * dim * 2 > emb_data.len) return error.EmbeddingSizeMismatch;
            const gop = try rows.getOrPut(gpa, u);
            if (!gop.found_existing) gop.value_ptr.* = .{ .data = emb_data[r * dim * 2 ..][0 .. dim * 2] };
            r += 1;
        }
        if (emb_data.len != r * dim * 2) return error.EmbeddingSizeMismatch;
    }
    hdr.emb_dim = dim;
    hdr.embeddings = pos.*;
    const zero: [dim * 2]u8 = @splat(0);
    var n: usize = 0;
    for (docs) |doc| {
        if (rows.get(doc.url)) |row| {
            try w.writeAll(row.data);
            n += 1;
        } else try w.writeAll(&zero);
        pos.* += dim * 2;
    }
    return n;
}
