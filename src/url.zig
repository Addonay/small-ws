//! URL parsing, resolution and normalisation for the crawler.
//!
//! Only http and https URLs are accepted. Normalisation makes two spellings of
//! the same page compare equal: lower-case scheme and host, no default port, no
//! fragment, dot segments removed, tracking parameters dropped.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Url = struct {
    scheme: []const u8, // "http" or "https"
    host: []const u8, // lower-case, no port
    port: ?u16,
    path: []const u8, // always starts with '/'
    query: []const u8, // without '?', may be empty
};

pub const Error = error{ InvalidUrl, UnsupportedScheme, OutOfMemory };

fn isSchemeChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '+' or c == '-' or c == '.';
}

/// Parses an absolute http(s) URL. Slices point into `s`; host is NOT lowered
/// here (see `normalize`).
pub fn parse(s_in: []const u8) Error!Url {
    const s = std.mem.trim(u8, s_in, " \t\r\n");
    const colon = std.mem.indexOfScalar(u8, s, ':') orelse return error.InvalidUrl;
    const scheme = s[0..colon];
    if (scheme.len == 0) return error.InvalidUrl;
    for (scheme) |c| if (!isSchemeChar(c)) return error.InvalidUrl;
    if (!std.ascii.eqlIgnoreCase(scheme, "http") and !std.ascii.eqlIgnoreCase(scheme, "https"))
        return error.UnsupportedScheme;
    var rest = s[colon + 1 ..];
    if (!std.mem.startsWith(u8, rest, "//")) return error.InvalidUrl;
    rest = rest[2..];
    // Authority ends at the first '/', '?' or '#'.
    var end: usize = rest.len;
    for (rest, 0..) |c, i| {
        if (c == '/' or c == '?' or c == '#') {
            end = i;
            break;
        }
    }
    var authority = rest[0..end];
    rest = rest[end..];
    // Drop userinfo.
    if (std.mem.lastIndexOfScalar(u8, authority, '@')) |at| authority = authority[at + 1 ..];
    var host = authority;
    var port: ?u16 = null;
    if (std.mem.lastIndexOfScalar(u8, authority, ':')) |pc| {
        if (std.mem.indexOfScalar(u8, authority, ']') == null or pc > std.mem.indexOfScalar(u8, authority, ']').?) {
            host = authority[0..pc];
            const ps = authority[pc + 1 ..];
            if (ps.len > 0) port = std.fmt.parseInt(u16, ps, 10) catch return error.InvalidUrl;
        }
    }
    if (host.len == 0 or host.len > 253) return error.InvalidUrl;
    for (host) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '.' or c == '_' or c == '[' or c == ']' or c == ':'))
            return error.InvalidUrl;
    }
    // Strip fragment.
    if (std.mem.indexOfScalar(u8, rest, '#')) |h| rest = rest[0..h];
    var path: []const u8 = rest;
    var query: []const u8 = "";
    if (std.mem.indexOfScalar(u8, rest, '?')) |q| {
        path = rest[0..q];
        query = rest[q + 1 ..];
    }
    if (path.len == 0) path = "/";
    return .{ .scheme = scheme, .host = host, .port = port, .path = path, .query = query };
}

/// Query parameters that only track clicks and never change page content.
fn isTrackingParam(name: []const u8) bool {
    const prefixes = [_][]const u8{ "utm_", "mc_", "_hs" };
    for (prefixes) |p| if (std.ascii.startsWithIgnoreCase(name, p)) return true;
    const exact = [_][]const u8{ "fbclid", "gclid", "ref", "ref_src", "source", "mkt_tok", "igshid", "yclid", "dclid" };
    for (exact) |e| if (std.ascii.eqlIgnoreCase(name, e)) return true;
    return false;
}

/// Removes "." and ".." segments (RFC 3986 section 5.2.4). Writes into `out`.
fn removeDotSegments(out: *std.ArrayList(u8), gpa: Allocator, path: []const u8) !void {
    var segs: std.ArrayList([]const u8) = .empty;
    defer segs.deinit(gpa);
    var it = std.mem.splitScalar(u8, path, '/');
    _ = it.next(); // leading empty segment before first '/'
    var trailing_slash = false;
    while (it.next()) |seg| {
        trailing_slash = false;
        if (std.mem.eql(u8, seg, ".")) {
            trailing_slash = true;
        } else if (std.mem.eql(u8, seg, "..")) {
            if (segs.items.len > 0) _ = segs.pop();
            trailing_slash = true;
        } else {
            try segs.append(gpa, seg);
        }
    }
    try out.append(gpa, '/');
    for (segs.items, 0..) |seg, i| {
        try out.appendSlice(gpa, seg);
        if (i + 1 < segs.items.len) try out.append(gpa, '/');
    }
    if (trailing_slash and segs.items.len > 0 and out.items[out.items.len - 1] != '/') try out.append(gpa, '/');
}

/// Returns the canonical string form of `u`. Caller owns the memory.
pub fn normalize(gpa: Allocator, u: Url) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const https = std.ascii.eqlIgnoreCase(u.scheme, "https");
    try out.appendSlice(gpa, if (https) "https://" else "http://");
    var host = u.host;
    if (host.len > 0 and host[host.len - 1] == '.') host = host[0 .. host.len - 1];
    for (host) |c| try out.append(gpa, std.ascii.toLower(c));
    if (u.port) |p| {
        const default: u16 = if (https) 443 else 80;
        if (p != default) {
            var buf: [8]u8 = undefined;
            try out.appendSlice(gpa, std.fmt.bufPrint(&buf, ":{d}", .{p}) catch unreachable);
        }
    }
    try removeDotSegments(&out, gpa, u.path);
    // Strip index files: "/blog/index.html" and "/blog/" are the same page on nearly every host.
    const idx = [_][]const u8{ "/index.html", "/index.htm", "/index.php" };
    for (idx) |suffix| {
        if (std.mem.endsWith(u8, out.items, suffix)) {
            out.shrinkRetainingCapacity(out.items.len - suffix.len + 1);
            break;
        }
    }
    if (u.query.len > 0) {
        var first = true;
        var qit = std.mem.splitScalar(u8, u.query, '&');
        while (qit.next()) |kv| {
            if (kv.len == 0) continue;
            const name = if (std.mem.indexOfScalar(u8, kv, '=')) |e| kv[0..e] else kv;
            if (isTrackingParam(name)) continue;
            try out.append(gpa, if (first) '?' else '&');
            try out.appendSlice(gpa, kv);
            first = false;
        }
    }
    return out.toOwnedSlice(gpa);
}

/// Parses and normalises in one step.
pub fn canonical(gpa: Allocator, s: []const u8) Error![]u8 {
    return normalize(gpa, try parse(s));
}

/// Resolves `ref` (an href) against the absolute, already canonical `base`.
/// Returns a canonical absolute URL, or an error for non-http links
/// (mailto:, javascript:, data: ...). Caller owns the memory.
pub fn resolve(gpa: Allocator, base_str: []const u8, ref_in: []const u8) Error![]u8 {
    const ref = std.mem.trim(u8, ref_in, " \t\r\n");
    if (ref.len == 0) return error.InvalidUrl;
    if (ref[0] == '#') return error.InvalidUrl; // same page
    // Absolute URL with a scheme?
    if (std.mem.indexOfScalar(u8, ref, ':')) |c| {
        const before = ref[0..c];
        var is_scheme = before.len > 0 and std.ascii.isAlphabetic(before[0]);
        for (before) |ch| if (!isSchemeChar(ch)) {
            is_scheme = false;
        };
        if (is_scheme) return canonical(gpa, ref);
    }
    const base = try parse(base_str);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, base.scheme);
    try buf.appendSlice(gpa, "://");
    if (std.mem.startsWith(u8, ref, "//")) {
        buf.clearRetainingCapacity();
        try buf.appendSlice(gpa, base.scheme);
        try buf.append(gpa, ':');
        try buf.appendSlice(gpa, ref);
        return canonical(gpa, buf.items);
    }
    try buf.appendSlice(gpa, base.host);
    if (base.port) |p| try buf.print(gpa, ":{d}", .{p});
    if (ref[0] == '/') {
        try buf.appendSlice(gpa, ref);
    } else if (ref[0] == '?') {
        try buf.appendSlice(gpa, base.path);
        try buf.appendSlice(gpa, ref);
    } else {
        // Relative path: merge with the base path's directory.
        const dir_end = (std.mem.lastIndexOfScalar(u8, base.path, '/') orelse 0) + 1;
        try buf.appendSlice(gpa, base.path[0..dir_end]);
        try buf.appendSlice(gpa, ref);
    }
    return canonical(gpa, buf.items);
}

/// Host of a canonical URL (the slice between "://" and the next '/').
pub fn hostOf(canon: []const u8) []const u8 {
    const start = (std.mem.indexOf(u8, canon, "://") orelse return "") + 3;
    const rest = canon[start..];
    const end = std.mem.indexOfAny(u8, rest, "/?") orelse rest.len;
    return rest[0..end];
}

/// Path plus query of a canonical URL, for robots.txt matching.
pub fn pathQueryOf(canon: []const u8) []const u8 {
    const start = (std.mem.indexOf(u8, canon, "://") orelse return "/") + 3;
    const rest = canon[start..];
    const slash = std.mem.indexOfAny(u8, rest, "/?") orelse return "/";
    return rest[slash..];
}

/// Registrable-ish domain: the last two labels, or three for common
/// two-part public suffixes like co.uk. Good enough for grouping hosts.
pub fn siteOf(host: []const u8) []const u8 {
    var dots: [3]usize = undefined;
    var n: usize = 0;
    var i: usize = host.len;
    while (i > 0) : (i -= 1) {
        if (host[i - 1] == '.') {
            if (n < 3) dots[n] = i - 1;
            n += 1;
        }
    }
    if (n < 1) return host;
    const two = if (n >= 2) host[dots[1] + 1 ..] else host;
    const second_level = [_][]const u8{ "co.uk", "org.uk", "ac.uk", "com.au", "net.au", "co.nz", "co.jp", "com.br", "co.za", "co.ke", "or.ke", "github.io", "gitlab.io", "neocities.org", "netlify.app", "pages.dev", "vercel.app", "bearblog.dev", "srht.site", "codeberg.page" };
    for (second_level) |sl| {
        if (std.mem.eql(u8, two, sl)) {
            return if (n >= 3) host[dots[2] + 1 ..] else host;
        }
    }
    return two;
}

const testing = std.testing;

test "parse and normalize" {
    const a = testing.allocator;
    const cases = [_][2][]const u8{
        .{ "HTTP://Example.COM:80/a/./b/../c?utm_source=x&id=3#frag", "http://example.com/a/c?id=3" },
        .{ "https://example.com", "https://example.com/" },
        .{ "https://example.com:8443/x/", "https://example.com:8443/x/" },
        .{ "https://user:pw@example.com/blog/index.html", "https://example.com/blog/" },
        .{ "https://example.com/a/b/..", "https://example.com/a/" },
        .{ "https://example.com/?fbclid=1", "https://example.com/" },
    };
    for (cases) |c| {
        const got = try canonical(a, c[0]);
        defer a.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
    try testing.expectError(error.UnsupportedScheme, parse("ftp://x.org/"));
    try testing.expectError(error.InvalidUrl, parse("http://exa mple.com/"));
}

test "resolve" {
    const a = testing.allocator;
    const base = "https://blog.example.org/posts/2024/hello.html";
    const cases = [_][2][]const u8{
        .{ "world.html", "https://blog.example.org/posts/2024/world.html" },
        .{ "../about/", "https://blog.example.org/posts/about/" },
        .{ "/feed.xml", "https://blog.example.org/feed.xml" },
        .{ "//other.net/x", "https://other.net/x" },
        .{ "?page=2", "https://blog.example.org/posts/2024/hello.html?page=2" },
        .{ "http://Else.com", "http://else.com/" },
    };
    for (cases) |c| {
        const got = try resolve(a, base, c[0]);
        defer a.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
    try testing.expectError(error.UnsupportedScheme, resolve(a, base, "mailto:me@x.org"));
    try testing.expectError(error.UnsupportedScheme, resolve(a, base, "javascript:void(0)"));
    try testing.expectError(error.InvalidUrl, resolve(a, base, "#top"));
}

test "host helpers" {
    try testing.expectEqualStrings("blog.example.org", hostOf("https://blog.example.org/x?y"));
    try testing.expectEqualStrings("/x?y", pathQueryOf("https://blog.example.org/x?y"));
    try testing.expectEqualStrings("example.org", siteOf("blog.example.org"));
    try testing.expectEqualStrings("bbc.co.uk", siteOf("www.bbc.co.uk"));
    try testing.expectEqualStrings("alice.github.io", siteOf("alice.github.io"));
}
