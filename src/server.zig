//! HTTP server: GET /api/search?q=...&k=10&rerank=1 returns JSON; other paths
//! serve the static front end from --web. One thread per connection.
const std = @import("std");
const search = @import("search.zig");
const bert = @import("bert.zig");
const main = @import("main.zig");
const Allocator = std.mem.Allocator;

const Ctx = struct {
    gpa: Allocator,
    engine: search.Engine,
    web_dir: []const u8,
    params: search.Params,
};

pub fn cmd(gpa: Allocator, args: *main.Args) !void {
    var index: ?[]const u8 = null;
    var model: ?[]const u8 = null;
    var web: []const u8 = "web";
    var port: u16 = 8080;
    var host: []const u8 = "127.0.0.1";
    var params: search.Params = .{};
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--index")) {
            index = args.value(a);
        } else if (std.mem.eql(u8, a, "--model")) {
            model = args.value(a);
        } else if (std.mem.eql(u8, a, "--web")) {
            web = args.value(a);
        } else if (std.mem.eql(u8, a, "--port")) {
            port = args.int(u16, a);
        } else if (std.mem.eql(u8, a, "--host")) {
            host = args.value(a);
        } else if (std.mem.eql(u8, a, "--alpha")) {
            params.alpha = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --alpha", .{});
        } else if (std.mem.eql(u8, a, "--prior")) {
            params.prior_weight = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --prior", .{});
        } else main.fatal("unknown flag {s}", .{a});
    }
    var ctx: Ctx = .{
        .gpa = gpa,
        .engine = .{ .idx = try search.Index.open(index orelse main.fatal("serve needs --index", .{})) },
        .web_dir = web,
        .params = params,
    };
    if (model) |m| ctx.engine.encoder = try bert.Encoder.load(gpa, m);
    const addr = try std.net.Address.parseIp(host, port);
    var server = try addr.listen(.{ .reuse_address = true });
    defer server.deinit();
    std.debug.print("serving {d} documents on http://{s}:{d} (rerank {s})\n", .{ ctx.engine.idx.nDocs(), host, port, if (ctx.engine.encoder != null) "on" else "off" });
    while (true) {
        const conn = server.accept() catch |e| {
            std.log.err("accept: {}", .{e});
            continue;
        };
        const t = std.Thread.spawn(.{}, handle, .{ &ctx, conn }) catch {
            conn.stream.close();
            continue;
        };
        t.detach();
    }
}

fn handle(ctx: *Ctx, conn: std.net.Server.Connection) void {
    defer conn.stream.close();
    var rbuf: [16 * 1024]u8 = undefined;
    var wbuf: [64 * 1024]u8 = undefined;
    var reader = conn.stream.reader(&rbuf);
    var writer = conn.stream.writer(&wbuf);
    var http = std.http.Server.init(reader.interface(), &writer.interface);
    while (true) {
        var req = http.receiveHead() catch return;
        serveOne(ctx, &req) catch |e| {
            std.log.err("request failed: {}", .{e});
            return;
        };
        if (!req.head.keep_alive) return;
    }
}

fn queryParam(target: []const u8, name: []const u8, buf: []u8) ?[]const u8 {
    const q = std.mem.indexOfScalar(u8, target, '?') orelse return null;
    var it = std.mem.splitScalar(u8, target[q + 1 ..], '&');
    while (it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        if (!std.mem.eql(u8, kv[0..eq], name)) continue;
        // Percent-decode, '+' means space.
        const raw = kv[eq + 1 ..];
        var n: usize = 0;
        var i: usize = 0;
        while (i < raw.len and n < buf.len) : (n += 1) {
            if (raw[i] == '+') {
                buf[n] = ' ';
                i += 1;
            } else if (raw[i] == '%' and i + 2 < raw.len) {
                buf[n] = std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch '?';
                i += 3;
            } else {
                buf[n] = raw[i];
                i += 1;
            }
        }
        return buf[0..n];
    }
    return null;
}

fn serveOne(ctx: *Ctx, req: *std.http.Server.Request) !void {
    const target = req.head.target;
    const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;
    if (std.mem.eql(u8, path, "/api/search")) return apiSearch(ctx, req, target);
    if (std.mem.eql(u8, path, "/api/health")) {
        return req.respond("{\"ok\":true}\n", .{ .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    }
    // Static files, no directory traversal.
    const rel = if (std.mem.eql(u8, path, "/")) "index.html" else path[1..];
    if (std.mem.indexOf(u8, rel, "..") != null or rel.len == 0) return req.respond("bad path\n", .{ .status = .bad_request });
    var dir = std.fs.cwd().openDir(ctx.web_dir, .{}) catch return req.respond("no web dir\n", .{ .status = .not_found });
    defer dir.close();
    const body = dir.readFileAlloc(ctx.gpa, rel, 4 << 20) catch return req.respond("not found\n", .{ .status = .not_found });
    defer ctx.gpa.free(body);
    const ct = if (std.mem.endsWith(u8, rel, ".html")) "text/html; charset=utf-8" else if (std.mem.endsWith(u8, rel, ".js")) "text/javascript" else if (std.mem.endsWith(u8, rel, ".css")) "text/css" else if (std.mem.endsWith(u8, rel, ".svg")) "image/svg+xml" else if (std.mem.endsWith(u8, rel, ".json")) "application/json" else "application/octet-stream";
    try req.respond(body, .{ .extra_headers = &.{ .{ .name = "content-type", .value = ct }, .{ .name = "cache-control", .value = "no-cache" } } });
}

fn apiSearch(ctx: *Ctx, req: *std.http.Server.Request, target: []const u8) !void {
    var qbuf: [512]u8 = undefined;
    var kbuf: [8]u8 = undefined;
    var rbuf: [8]u8 = undefined;
    const q = queryParam(target, "q", &qbuf) orelse "";
    const k = if (queryParam(target, "k", &kbuf)) |s| std.fmt.parseInt(usize, s, 10) catch 10 else 10;
    const want_rerank = if (queryParam(target, "rerank", &rbuf)) |s| !std.mem.eql(u8, s, "0") else true;
    var arena = std.heap.ArenaAllocator.init(ctx.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const t0 = std.time.nanoTimestamp();
    // With a model loaded the default is hybrid retrieval (the best system in
    // eval/); rerank=0 gives plain BM25 for comparison.
    const use_hybrid = want_rerank and ctx.engine.encoder != null and ctx.engine.idx.hdr.emb_dim > 0 and q.len > 0;
    const hits = if (use_hybrid) try ctx.engine.hybrid(ctx.gpa, q, @min(k, 50), ctx.params) else try ctx.engine.search(ctx.gpa, q, @min(k, 50), ctx.params, false);
    defer ctx.gpa.free(hits);
    const us = @divTrunc(std.time.nanoTimestamp() - t0, 1000);
    const terms = try search.queryTerms(ctx.gpa, q);
    defer search.freeTerms(ctx.gpa, terms);
    var out: std.Io.Writer.Allocating = .init(a);
    try search.writeJson(a, &out.writer, &ctx.engine.idx, hits, terms, q, us);
    try req.respond(out.written(), .{ .extra_headers = &.{
        .{ .name = "content-type", .value = "application/json; charset=utf-8" },
        .{ .name = "access-control-allow-origin", .value = "*" },
        .{ .name = "x-ranking", .value = if (use_hybrid) "hybrid" else "bm25" },
    } });
}

test "query param decoding" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("zig allocators & more", queryParam("/api/search?k=3&q=zig+allocators+%26+more", "q", &buf).?);
    try std.testing.expectEqual(@as(?[]const u8, null), queryParam("/api/search?k=3", "q", &buf));
}
