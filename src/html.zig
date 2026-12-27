//! A small, forgiving HTML scanner.
//!
//! It is not a DOM parser. It walks the bytes once and pulls out what a search
//! engine needs: title, meta description, language, canonical link, robots
//! directives, outgoing links with their anchor text, and the visible text with
//! navigation, headers, footers, scripts and styles left out. It also counts the
//! signals the spam filter uses (ad and tracker scripts, affiliate links, link
//! density).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Link = struct {
    href: []const u8,
    nofollow: bool,
};

pub const Page = struct {
    title: []const u8 = "",
    description: []const u8 = "",
    lang: []const u8 = "",
    canonical: []const u8 = "",
    base_href: []const u8 = "",
    noindex: bool = false,
    nofollow: bool = false,
    text: []const u8 = "",
    links: []Link = &.{},
    // Spam signals
    n_scripts: u32 = 0,
    n_ad_scripts: u32 = 0,
    n_tracker_scripts: u32 = 0,
    n_iframes: u32 = 0,
    n_affiliate_links: u32 = 0,
    anchor_chars: u32 = 0,
    n_forms: u32 = 0,
};

pub const Options = struct {
    max_text: usize = 64 * 1024,
    max_links: usize = 500,
};

const skip_text_tags = [_][]const u8{ "nav", "header", "footer", "aside", "noscript", "svg", "template", "form", "select", "button", "menu", "dialog" };
const raw_text_tags = [_][]const u8{ "script", "style", "textarea", "xmp", "iframe", "noframes" };
const block_tags = [_][]const u8{ "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th", "table", "section", "article", "main", "blockquote", "pre", "hr", "dd", "dt", "dl", "figure", "figcaption", "title" };

/// Script hosts of ad networks. Small-web sites almost never load these;
/// content farms almost always do.
const ad_hosts = [_][]const u8{ "doubleclick.net", "googlesyndication.com", "googletagservices.com", "adservice.google", "amazon-adsystem.com", "taboola.com", "outbrain.com", "criteo.", "adnxs.com", "pubmatic.com", "rubiconproject.com", "media.net", "ezoic", "mediavine", "adthrive", "zemanta", "revcontent", "mgid.com", "propellerads", "popads", "adsterra", "sharethrough", "teads.tv", "33across", "openx.net", "yieldmo", "sovrn", "infolinks", "adsbygoogle", "raptive", "freestar", "setupad" };

/// Cross-site trackers: weaker evidence, plenty of personal sites embed one.
const tracker_hosts = [_][]const u8{ "facebook.net", "connect.facebook", "hotjar.com", "quantserve.com", "scorecardresearch.com", "moatads.com", "clarity.ms", "tiktok.com/i18n/pixel", "snap.licdn.com", "ads-twitter.com" };

const affiliate_markers = [_][]const u8{ "amzn.to/", "shareasale.com", "awin1.com", "clickbank.net", "partnerize", "linksynergy", "go.skimresources", "redirect.viglink", "anrdoezrs", "jdoqocy", "tkqlhce", "dpbolvw", "aff_id=", "affid=", "?aff=", "&aff=" };

fn isAffiliate(href: []const u8) bool {
    if (containsAnyIgnoreCase(href, &affiliate_markers)) return true;
    // Amazon associate links: an amazon host with a tag= parameter.
    return std.ascii.indexOfIgnoreCase(href, "amazon.") != null and std.ascii.indexOfIgnoreCase(href, "tag=") != null;
}

fn inList(name: []const u8, list: []const []const u8) bool {
    for (list) |t| if (std.ascii.eqlIgnoreCase(name, t)) return true;
    return false;
}

fn containsAnyIgnoreCase(hay: []const u8, needles: []const []const u8) bool {
    for (needles) |n| if (std.ascii.indexOfIgnoreCase(hay, n) != null) return true;
    return false;
}

const Attr = struct { name: []const u8, value: []const u8 };

const Tag = struct {
    name: []const u8,
    end: bool,
    self_closing: bool,
    attrs_raw: []const u8,

    fn attr(t: Tag, want: []const u8) ?[]const u8 {
        var it = AttrIter{ .s = t.attrs_raw };
        while (it.next()) |a| if (std.ascii.eqlIgnoreCase(a.name, want)) return a.value;
        return null;
    }
};

const AttrIter = struct {
    s: []const u8,
    i: usize = 0,

    fn next(self: *AttrIter) ?Attr {
        const s = self.s;
        while (self.i < s.len and (std.ascii.isWhitespace(s[self.i]) or s[self.i] == '/')) self.i += 1;
        if (self.i >= s.len) return null;
        const ns = self.i;
        while (self.i < s.len and !std.ascii.isWhitespace(s[self.i]) and s[self.i] != '=' and s[self.i] != '/') self.i += 1;
        const name = s[ns..self.i];
        while (self.i < s.len and std.ascii.isWhitespace(s[self.i])) self.i += 1;
        if (self.i >= s.len or s[self.i] != '=') return .{ .name = name, .value = "" };
        self.i += 1;
        while (self.i < s.len and std.ascii.isWhitespace(s[self.i])) self.i += 1;
        if (self.i >= s.len) return .{ .name = name, .value = "" };
        const q = s[self.i];
        if (q == '"' or q == '\'') {
            self.i += 1;
            const vs = self.i;
            while (self.i < s.len and s[self.i] != q) self.i += 1;
            const v = s[vs..self.i];
            if (self.i < s.len) self.i += 1;
            return .{ .name = name, .value = v };
        }
        const vs = self.i;
        while (self.i < s.len and !std.ascii.isWhitespace(s[self.i])) self.i += 1;
        return .{ .name = name, .value = s[vs..self.i] };
    }
};

/// Appends `s` to `out` with HTML entities decoded.
pub fn decodeEntities(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c != '&') {
            try out.append(gpa, c);
            i += 1;
            continue;
        }
        const semi = std.mem.indexOfScalarPos(u8, s, i, ';');
        if (semi == null or semi.? - i > 10) {
            try out.append(gpa, '&');
            i += 1;
            continue;
        }
        const ent = s[i + 1 .. semi.?];
        var cp: ?u21 = null;
        if (ent.len > 1 and ent[0] == '#') {
            const num = if (ent[1] == 'x' or ent[1] == 'X')
                std.fmt.parseInt(u21, ent[2..], 16) catch null
            else
                std.fmt.parseInt(u21, ent[1..], 10) catch null;
            if (num) |n| {
                if (n > 0 and n <= 0x10FFFF and !(n >= 0xD800 and n <= 0xDFFF)) cp = n;
            }
        } else {
            const named = [_]struct { []const u8, u21 }{
                .{ "amp", '&' },     .{ "lt", '<' },       .{ "gt", '>' },      .{ "quot", '"' },
                .{ "apos", '\'' },   .{ "nbsp", ' ' },     .{ "mdash", 0x2014 }, .{ "ndash", 0x2013 },
                .{ "hellip", 0x2026 }, .{ "rsquo", 0x2019 }, .{ "lsquo", 0x2018 }, .{ "rdquo", 0x201D },
                .{ "ldquo", 0x201C }, .{ "copy", 0xA9 },    .{ "middot", 0xB7 }, .{ "eacute", 0xE9 },
                .{ "laquo", 0xAB },  .{ "raquo", 0xBB },   .{ "times", 0xD7 },  .{ "bull", 0x2022 },
                .{ "mldr", 0x2026 }, .{ "rarr", 0x2192 },  .{ "larr", 0x2190 }, .{ "shy", 0xAD },
            };
            for (named) |n| if (std.mem.eql(u8, ent, n[0])) {
                cp = n[1];
            };
        }
        if (cp) |code| {
            var buf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(code, &buf) catch {
                i = semi.? + 1;
                continue;
            };
            try out.appendSlice(gpa, buf[0..len]);
            i = semi.? + 1;
        } else {
            try out.append(gpa, '&');
            i += 1;
        }
    }
}

/// Appends text, collapsing runs of whitespace into one space.
fn appendText(gpa: Allocator, out: *std.ArrayList(u8), raw: []const u8, limit: usize) !void {
    if (out.items.len >= limit) return;
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    try decodeEntities(gpa, &tmp, raw);
    for (tmp.items) |c| {
        // Stop at the limit, but only on a character boundary.
        if (out.items.len >= limit and (c & 0xC0) != 0x80) return;
        if (std.ascii.isWhitespace(c)) {
            if (out.items.len > 0 and out.items[out.items.len - 1] != ' ' and out.items[out.items.len - 1] != '\n')
                try out.append(gpa, ' ');
        } else {
            try out.append(gpa, c);
        }
    }
}

fn breakText(gpa: Allocator, out: *std.ArrayList(u8)) !void {
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') out.items.len -= 1;
    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(gpa, '\n');
}

fn trimmedDecoded(gpa: Allocator, raw: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try appendText(gpa, &out, raw, 2048);
    return std.mem.trim(u8, out.items, " \n");
}

/// Parses `html`. All returned slices are allocated from `arena`.
pub fn parse(arena: Allocator, html: []const u8, opts: Options) !Page {
    var page: Page = .{};
    var main_text: std.ArrayList(u8) = .empty;
    var all_text: std.ArrayList(u8) = .empty;
    var links: std.ArrayList(Link) = .empty;
    var title_buf: std.ArrayList(u8) = .empty;

    var skip_depth: u32 = 0;
    var in_title = false;
    var in_anchor = false;
    var i: usize = 0;
    var text_start: usize = 0;

    while (i < html.len) {
        if (html[i] != '<') {
            i += 1;
            continue;
        }
        // Flush text before the tag.
        if (i > text_start) {
            const t = html[text_start..i];
            if (in_title) {
                try appendText(arena, &title_buf, t, 512);
            } else {
                try appendText(arena, &all_text, t, opts.max_text);
                if (skip_depth == 0) try appendText(arena, &main_text, t, opts.max_text);
                if (in_anchor) page.anchor_chars +|= @intCast(@min(t.len, std.math.maxInt(u32)));
            }
        }
        // Comment
        if (std.mem.startsWith(u8, html[i..], "<!--")) {
            const e = std.mem.indexOfPos(u8, html, i + 4, "-->") orelse html.len;
            i = @min(html.len, e + 3);
            text_start = i;
            continue;
        }
        // Doctype / CDATA / processing instruction
        if (i + 1 < html.len and (html[i + 1] == '!' or html[i + 1] == '?')) {
            const e = std.mem.indexOfScalarPos(u8, html, i, '>') orelse html.len;
            i = @min(html.len, e + 1);
            text_start = i;
            continue;
        }
        // Tag
        var j = i + 1;
        const is_end = j < html.len and html[j] == '/';
        if (is_end) j += 1;
        const name_start = j;
        while (j < html.len and (std.ascii.isAlphanumeric(html[j]) or html[j] == '-' or html[j] == ':')) j += 1;
        if (j == name_start) {
            // Not a tag, e.g. "a < b". Treat '<' as text.
            i += 1;
            continue;
        }
        const name = html[name_start..j];
        // Find tag end, respecting quotes.
        var k = j;
        var quote: u8 = 0;
        while (k < html.len) : (k += 1) {
            const c = html[k];
            if (quote != 0) {
                if (c == quote) quote = 0;
            } else if (c == '"' or c == '\'') {
                quote = c;
            } else if (c == '>') break;
        }
        const tag_end = @min(k, html.len);
        var attrs_raw = html[j..tag_end];
        const self_closing = attrs_raw.len > 0 and attrs_raw[attrs_raw.len - 1] == '/';
        if (self_closing) attrs_raw = attrs_raw[0 .. attrs_raw.len - 1];
        const tag = Tag{ .name = name, .end = is_end, .self_closing = self_closing, .attrs_raw = attrs_raw };
        i = @min(html.len, tag_end + 1);
        text_start = i;

        if (inList(name, &block_tags)) {
            try breakText(arena, &all_text);
            if (skip_depth == 0) try breakText(arena, &main_text);
        }

        if (!is_end and inList(name, &raw_text_tags)) {
            if (std.ascii.eqlIgnoreCase(name, "script")) {
                page.n_scripts += 1;
                if (tag.attr("src")) |src| {
                    if (containsAnyIgnoreCase(src, &ad_hosts)) page.n_ad_scripts += 1 else if (containsAnyIgnoreCase(src, &tracker_hosts)) page.n_tracker_scripts += 1;
                }
            }
            if (std.ascii.eqlIgnoreCase(name, "iframe")) {
                page.n_iframes += 1;
                if (tag.attr("src")) |src| if (containsAnyIgnoreCase(src, &ad_hosts)) {
                    page.n_ad_scripts += 1;
                };
            }
            if (self_closing) continue;
            // Skip to the matching end tag, and look inside inline scripts for ad loaders.
            var close_buf: [16]u8 = undefined;
            const close = std.fmt.bufPrint(&close_buf, "</{s}", .{name}) catch continue;
            const e = std.ascii.indexOfIgnoreCasePos(html, i, close) orelse html.len;
            if (std.ascii.eqlIgnoreCase(name, "script") and tag.attr("src") == null) {
                const body = html[i..e];
                if (containsAnyIgnoreCase(body, &ad_hosts)) page.n_ad_scripts += 1 else if (containsAnyIgnoreCase(body, &tracker_hosts)) page.n_tracker_scripts += 1;
            }
            const gt = std.mem.indexOfScalarPos(u8, html, e, '>') orelse html.len;
            i = @min(html.len, gt + 1);
            text_start = i;
            continue;
        }

        if (inList(name, &skip_text_tags)) {
            if (std.ascii.eqlIgnoreCase(name, "form") and !is_end) page.n_forms += 1;
            if (is_end) {
                if (skip_depth > 0) skip_depth -= 1;
            } else if (!self_closing) skip_depth += 1;
            continue;
        }

        if (std.ascii.eqlIgnoreCase(name, "title")) {
            // Only the first <title> outside <svg>.
            if (!is_end and page.title.len == 0 and title_buf.items.len == 0) in_title = true else if (is_end and in_title) {
                in_title = false;
                page.title = std.mem.trim(u8, title_buf.items, " \n");
            }
            continue;
        }
        if (is_end) {
            if (std.ascii.eqlIgnoreCase(name, "a")) in_anchor = false;
            continue;
        }
        if (std.ascii.eqlIgnoreCase(name, "html")) {
            if (tag.attr("lang")) |l| page.lang = try arena.dupe(u8, l[0..@min(l.len, 16)]);
        } else if (std.ascii.eqlIgnoreCase(name, "base")) {
            if (tag.attr("href")) |h| page.base_href = try arena.dupe(u8, h);
        } else if (std.ascii.eqlIgnoreCase(name, "meta")) {
            const mname = tag.attr("name") orelse tag.attr("property") orelse "";
            const content = tag.attr("content") orelse "";
            if (std.ascii.eqlIgnoreCase(mname, "description") or (page.description.len == 0 and std.ascii.eqlIgnoreCase(mname, "og:description"))) {
                page.description = try trimmedDecoded(arena, content);
            } else if (std.ascii.eqlIgnoreCase(mname, "robots") or std.ascii.eqlIgnoreCase(mname, "smallwebbot")) {
                if (std.ascii.indexOfIgnoreCase(content, "noindex") != null or std.ascii.indexOfIgnoreCase(content, "none") != null) page.noindex = true;
                if (std.ascii.indexOfIgnoreCase(content, "nofollow") != null or std.ascii.indexOfIgnoreCase(content, "none") != null) page.nofollow = true;
            }
        } else if (std.ascii.eqlIgnoreCase(name, "link")) {
            const rel = tag.attr("rel") orelse "";
            if (std.ascii.eqlIgnoreCase(rel, "canonical")) {
                if (tag.attr("href")) |h| page.canonical = try arena.dupe(u8, h);
            }
        } else if (std.ascii.eqlIgnoreCase(name, "a")) {
            in_anchor = !self_closing;
            if (tag.attr("href")) |h| {
                if (isAffiliate(h)) page.n_affiliate_links += 1;
                if (links.items.len < opts.max_links) {
                    const rel = tag.attr("rel") orelse "";
                    const nofollow = std.ascii.indexOfIgnoreCase(rel, "nofollow") != null or
                        std.ascii.indexOfIgnoreCase(rel, "sponsored") != null or
                        std.ascii.indexOfIgnoreCase(rel, "ugc") != null;
                    try links.append(arena, .{ .href = try arena.dupe(u8, h), .nofollow = nofollow });
                }
            }
        }
    }
    if (text_start < html.len and !in_title) {
        try appendText(arena, &all_text, html[text_start..], opts.max_text);
        if (skip_depth == 0) try appendText(arena, &main_text, html[text_start..], opts.max_text);
    }
    if (in_title and page.title.len == 0) page.title = std.mem.trim(u8, title_buf.items, " \n");

    // Boilerplate removal can eat everything on pages with unclosed <header>
    // or a <form> that wraps the whole body. Fall back to all text then.
    const main_trim = std.mem.trim(u8, main_text.items, " \n");
    const all_trim = std.mem.trim(u8, all_text.items, " \n");
    page.text = if (main_trim.len * 4 < all_trim.len and main_trim.len < 500) all_trim else main_trim;
    page.links = try links.toOwnedSlice(arena);
    return page;
}

const testing = std.testing;

test "extracts title, text, links and meta" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const html =
        \\<!DOCTYPE html><html lang="en-GB"><head>
        \\<title>My  Blog &amp; Notes</title>
        \\<meta name="description" content="Notes on &quot;Zig&quot;">
        \\<link rel="canonical" href="https://me.example/">
        \\<script src="https://pagead2.googlesyndication.com/x.js"></script>
        \\<style>body { color: red }</style>
        \\</head><body>
        \\<nav><a href="/">Home</a> <a href="/about">About</a></nav>
        \\<article><h1>Writing a crawler</h1><p>It&#39;s polite &mdash; it reads robots.txt.</p>
        \\<p>See <a href="https://other.example/post" rel="nofollow">this post</a> and <a href="https://amzn.to/abc">a book</a>.</p>
        \\<!-- <p>hidden</p> --></article>
        \\<footer>Copyright 2024</footer>
        \\</body></html>
    ;
    const p = try parse(arena.allocator(), html, .{});
    try testing.expectEqualStrings("My Blog & Notes", p.title);
    try testing.expectEqualStrings("Notes on \"Zig\"", p.description);
    try testing.expectEqualStrings("en-GB", p.lang);
    try testing.expectEqualStrings("https://me.example/", p.canonical);
    try testing.expect(std.mem.indexOf(u8, p.text, "Writing a crawler") != null);
    try testing.expect(std.mem.indexOf(u8, p.text, "It's polite \u{2014} it reads robots.txt.") != null);
    try testing.expect(std.mem.indexOf(u8, p.text, "Copyright") == null);
    try testing.expect(std.mem.indexOf(u8, p.text, "hidden") == null);
    try testing.expect(std.mem.indexOf(u8, p.text, "color") == null);
    try testing.expectEqual(@as(usize, 4), p.links.len);
    try testing.expect(p.links[2].nofollow);
    try testing.expectEqual(@as(u32, 1), p.n_ad_scripts);
    try testing.expectEqual(@as(u32, 1), p.n_affiliate_links);
}

test "robots meta and unclosed boilerplate fallback" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const html = "<html><head><meta name=robots content='noindex, nofollow'></head><body><header><p>All the real text lives inside an unclosed header element on this odd page.</p></body>";
    const p = try parse(arena.allocator(), html, .{});
    try testing.expect(p.noindex and p.nofollow);
    try testing.expect(std.mem.indexOf(u8, p.text, "real text") != null);
}

test "stray less-than and unquoted attributes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try parse(arena.allocator(), "<p>if a < b then<a href=/x?y=1>go</a></p>", .{});
    try testing.expect(std.mem.indexOf(u8, p.text, "if a < b then") != null);
    try testing.expectEqualStrings("/x?y=1", p.links[0].href);
}
