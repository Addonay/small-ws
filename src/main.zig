const std = @import("std");
const crawler = @import("crawler.zig");

pub const std_options: std.Options = .{ .log_level = .info };

const usage =
    \\sws: a search engine for the small web
    \\
    \\Usage:
    \\  sws crawl  --seeds FILE --out pages.jsonl [--blocklist FILE] [--workers N]
    \\             [--max-pages N] [--per-host N] [--max-hosts N] [--depth N]
    \\             [--seed-limit N] [--delay-ms N] [--budget-s N] [--skip earlier.jsonl]
    \\  sws index  --pages pages.jsonl [--pages more.jsonl] --out index.sws
    \\  sws search --index index.sws [--k 10] [--json] QUERY...
    \\  sws serve  --index index.sws [--port 8080] [--web web/] [--model DIR --emb FILE]
    \\  sws stats  --index index.sws
    \\  sws embed  --model DIR TEXT...
    \\  search batch mode: --queries q.tsv --run out.trec [--rerank --model DIR]
    \\
;

pub const Args = struct {
    list: []const [:0]const u8,
    i: usize = 0,

    pub fn next(self: *Args) ?[:0]const u8 {
        if (self.i >= self.list.len) return null;
        defer self.i += 1;
        return self.list[self.i];
    }

    pub fn value(self: *Args, flag: []const u8) [:0]const u8 {
        return self.next() orelse fatal("missing value for {s}", .{flag});
    }

    pub fn int(self: *Args, comptime T: type, flag: []const u8) T {
        const v = self.value(flag);
        return std.fmt.parseInt(T, v, 10) catch fatal("{s}: not a number: {s}", .{ flag, v });
    }
};

pub fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("error: " ++ fmt ++ "\n", args);
    std.process.exit(2);
}

pub fn main() !void {
    const gpa = std.heap.c_allocator;
    const argv = try std.process.argsAlloc(gpa);
    defer std.process.argsFree(gpa, argv);
    if (argv.len < 2) {
        std.debug.print("{s}", .{usage});
        std.process.exit(2);
    }
    var args = Args{ .list = argv[2..] };
    const cmd = argv[1];
    if (std.mem.eql(u8, cmd, "crawl")) return cmdCrawl(gpa, &args);
    if (std.mem.eql(u8, cmd, "index")) return @import("indexer.zig").cmd(gpa, &args);
    if (std.mem.eql(u8, cmd, "search")) return @import("search.zig").cmdSearch(gpa, &args);
    if (std.mem.eql(u8, cmd, "stats")) return @import("search.zig").cmdStats(gpa, &args);
    if (std.mem.eql(u8, cmd, "serve")) return @import("server.zig").cmd(gpa, &args);
    if (std.mem.eql(u8, cmd, "embed")) return @import("bert.zig").cmd(gpa, &args);
    std.debug.print("{s}", .{usage});
    std.process.exit(2);
}

fn cmdCrawl(gpa: std.mem.Allocator, args: *Args) !void {
    var cfg: crawler.Config = .{ .seeds_path = "", .out_path = "" };
    var skips: std.ArrayList([]const u8) = .empty;
    defer skips.deinit(gpa);
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--seeds")) {
            cfg.seeds_path = args.value(a);
        } else if (std.mem.eql(u8, a, "--out")) {
            cfg.out_path = args.value(a);
        } else if (std.mem.eql(u8, a, "--blocklist")) {
            cfg.blocklist_path = args.value(a);
        } else if (std.mem.eql(u8, a, "--workers")) {
            cfg.workers = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--max-pages")) {
            cfg.max_pages = args.int(u64, a);
        } else if (std.mem.eql(u8, a, "--per-host")) {
            cfg.max_pages_per_host = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--max-hosts")) {
            cfg.max_hosts = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--depth")) {
            cfg.max_new_host_depth = args.int(u8, a);
        } else if (std.mem.eql(u8, a, "--seed-limit")) {
            cfg.seed_limit = args.int(usize, a);
        } else if (std.mem.eql(u8, a, "--delay-ms")) {
            cfg.min_delay_ms = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--budget-s")) {
            cfg.time_budget_s = args.int(u64, a);
        } else if (std.mem.eql(u8, a, "--timeout-s")) {
            cfg.timeout_s = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--skip")) {
            try skips.append(gpa, args.value(a));
        } else fatal("unknown flag {s}", .{a});
    }
    if (cfg.seeds_path.len == 0 or cfg.out_path.len == 0) fatal("crawl needs --seeds and --out", .{});
    cfg.skip_paths = skips.items;
    var c = try crawler.Crawler.init(gpa, cfg);
    defer c.deinit();
    const n = try c.loadSeeds();
    if (skips.items.len > 0) std.debug.print("resuming: {d} pages already crawled\n", .{try c.loadSkip()});
    std.debug.print("loaded {d} seed URLs; {d} workers, budget {d}s, max {d} pages\n", .{ n, cfg.workers, cfg.time_budget_s, cfg.max_pages });
    try c.run();
}
