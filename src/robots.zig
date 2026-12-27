//! robots.txt parsing and matching (RFC 9309).
//!
//! We pick the group whose user-agent token matches ours (case-insensitive
//! substring of the product token), else the "*" group. Within a group the
//! longest matching rule wins; on a tie, Allow wins. `*` matches any run of
//! characters and a trailing `$` anchors the end.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Rule = struct {
    allow: bool,
    pattern: []const u8,
};

pub const Robots = struct {
    rules: []Rule,
    crawl_delay_ms: ?u32,
    sitemaps: [][]const u8,
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *Robots) void {
        self.arena.deinit();
    }

    /// Everything allowed (used when robots.txt is missing: 4xx).
    pub fn allowAll(gpa: Allocator) Robots {
        return .{ .rules = &.{}, .crawl_delay_ms = null, .sitemaps = &.{}, .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    /// Everything disallowed (used on 5xx / unreachable, per RFC 9309 2.3.1.4).
    pub fn disallowAll(gpa: Allocator) !Robots {
        var arena = std.heap.ArenaAllocator.init(gpa);
        const rules = try arena.allocator().alloc(Rule, 1);
        rules[0] = .{ .allow = false, .pattern = "/" };
        return .{ .rules = rules, .crawl_delay_ms = null, .sitemaps = &.{}, .arena = arena };
    }

    pub fn isAllowed(self: *const Robots, path: []const u8) bool {
        if (std.mem.eql(u8, path, "/robots.txt")) return true;
        var best_len: usize = 0;
        var best_allow = true;
        var matched = false;
        for (self.rules) |r| {
            if (r.pattern.len == 0) continue; // "Disallow:" with no value allows everything
            if (!matches(r.pattern, path)) continue;
            const l = r.pattern.len;
            if (!matched or l > best_len or (l == best_len and r.allow and !best_allow)) {
                best_len = l;
                best_allow = r.allow;
                matched = true;
            }
        }
        return best_allow;
    }
};

/// Glob match where '*' is any sequence and a final '$' anchors the end.
pub fn matches(pattern: []const u8, path: []const u8) bool {
    var pat = pattern;
    var anchored = false;
    if (pat.len > 0 and pat[pat.len - 1] == '$') {
        anchored = true;
        pat = pat[0 .. pat.len - 1];
    }
    return matchFrom(pat, path, anchored);
}

fn matchFrom(pat: []const u8, s: []const u8, anchored: bool) bool {
    // Iterative glob with backtracking on the last '*'.
    var p: usize = 0;
    var i: usize = 0;
    var star_p: ?usize = null;
    var star_i: usize = 0;
    while (true) {
        if (p == pat.len) {
            if (!anchored or i == s.len) return true;
            // anchored but input remains: backtrack
        } else if (pat[p] == '*') {
            star_p = p;
            star_i = i;
            p += 1;
            continue;
        } else if (i < s.len and pat[p] == s[i]) {
            p += 1;
            i += 1;
            continue;
        }
        if (star_p) |sp| {
            if (star_i >= s.len) return false;
            star_i += 1;
            i = star_i;
            p = sp + 1;
            continue;
        }
        return false;
    }
}

fn agentMatches(line_agent: []const u8, our_token: []const u8) bool {
    if (std.mem.eql(u8, line_agent, "*")) return false;
    return std.ascii.indexOfIgnoreCase(our_token, line_agent) != null or
        std.ascii.indexOfIgnoreCase(line_agent, our_token) != null;
}

/// Parses robots.txt `body` for the crawler named `our_token` (e.g. "SmallWebBot").
pub fn parse(gpa: Allocator, body: []const u8, our_token: []const u8) !Robots {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    var ours: std.ArrayList(Rule) = .empty;
    var star: std.ArrayList(Rule) = .empty;
    var sitemaps: std.ArrayList([]const u8) = .empty;
    var ours_delay: ?u32 = null;
    var star_delay: ?u32 = null;
    var found_ours = false;

    // State of the current group.
    var group_is_ours = false;
    var group_is_star = false;
    var in_agents = false; // consecutive user-agent lines form one group

    var lines = std.mem.splitScalar(u8, body, '\n');
    var n_lines: usize = 0;
    while (lines.next()) |raw| {
        n_lines += 1;
        if (n_lines > 20000) break; // pathological files
        var line = raw;
        if (std.mem.indexOfScalar(u8, line, '#')) |h| line = line[0..h];
        line = std.mem.trim(u8, line, " \t\r");
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(key, "user-agent")) {
            if (!in_agents) {
                group_is_ours = false;
                group_is_star = false;
            }
            in_agents = true;
            if (std.mem.eql(u8, val, "*")) group_is_star = true;
            if (agentMatches(val, our_token)) {
                group_is_ours = true;
                found_ours = true;
            }
            continue;
        }
        in_agents = false;
        if (std.ascii.eqlIgnoreCase(key, "sitemap")) {
            try sitemaps.append(a, try a.dupe(u8, val));
            continue;
        }
        const is_allow = std.ascii.eqlIgnoreCase(key, "allow");
        const is_disallow = std.ascii.eqlIgnoreCase(key, "disallow");
        if (is_allow or is_disallow) {
            const rule: Rule = .{ .allow = is_allow, .pattern = try a.dupe(u8, val) };
            if (group_is_ours) try ours.append(a, rule);
            if (group_is_star) try star.append(a, rule);
            continue;
        }
        if (std.ascii.eqlIgnoreCase(key, "crawl-delay")) {
            const secs = std.fmt.parseFloat(f64, val) catch continue;
            if (secs < 0 or secs > 3600) continue;
            const ms: u32 = @intFromFloat(secs * 1000.0);
            if (group_is_ours) ours_delay = ms;
            if (group_is_star) star_delay = ms;
        }
    }

    return .{
        .rules = if (found_ours) try ours.toOwnedSlice(a) else try star.toOwnedSlice(a),
        .crawl_delay_ms = if (found_ours) ours_delay else star_delay,
        .sitemaps = try sitemaps.toOwnedSlice(a),
        .arena = arena,
    };
}

const testing = std.testing;

test "glob matching" {
    try testing.expect(matches("/private", "/private/x"));
    try testing.expect(!matches("/private", "/pub"));
    try testing.expect(matches("/*.pdf$", "/docs/a.pdf"));
    try testing.expect(!matches("/*.pdf$", "/docs/a.pdf?x=1"));
    try testing.expect(matches("/a*b*c", "/aXXbYYc/zz"));
    try testing.expect(matches("*", "/anything"));
    try testing.expect(matches("/x$", "/x"));
    try testing.expect(!matches("/x$", "/xy"));
}

test "robots groups and precedence" {
    const txt =
        \\# comment
        \\User-agent: *
        \\Disallow: /private/
        \\Allow: /private/ok.html
        \\Crawl-delay: 5
        \\
        \\User-agent: BadBot
        \\Disallow: /
        \\
        \\Sitemap: https://example.com/sitemap.xml
    ;
    var r = try parse(testing.allocator, txt, "SmallWebBot");
    defer r.deinit();
    try testing.expect(r.isAllowed("/"));
    try testing.expect(!r.isAllowed("/private/secret"));
    try testing.expect(r.isAllowed("/private/ok.html"));
    try testing.expectEqual(@as(?u32, 5000), r.crawl_delay_ms);
    try testing.expectEqual(@as(usize, 1), r.sitemaps.len);

    var bad = try parse(testing.allocator, txt, "BadBot");
    defer bad.deinit();
    try testing.expect(!bad.isAllowed("/"));
}

test "specific group overrides star and grouped agents" {
    const txt =
        \\User-agent: Googlebot
        \\User-agent: smallwebbot
        \\Disallow: /drafts
        \\
        \\User-agent: *
        \\Disallow: /
    ;
    var r = try parse(testing.allocator, txt, "SmallWebBot");
    defer r.deinit();
    try testing.expect(r.isAllowed("/posts/1"));
    try testing.expect(!r.isAllowed("/drafts/2"));
}

test "empty disallow allows all" {
    var r = try parse(testing.allocator, "User-agent: *\nDisallow:\n", "SmallWebBot");
    defer r.deinit();
    try testing.expect(r.isAllowed("/anything"));
}
