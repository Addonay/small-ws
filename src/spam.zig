//! Spam scoring for crawled pages.
//!
//! Small-web pages are personal: no ad networks, few affiliate links, prose
//! rather than keyword lists. The score adds points for each sign of the
//! opposite. It is a heuristic with hand-set weights; `eval/spam_audit.py`
//! samples flagged and kept pages so the weights can be checked by hand.
const std = @import("std");
const html = @import("html.zig");
const tokenizer = @import("tokenizer.zig");

/// Pages scoring at least this are flagged.
pub const threshold: u32 = 4;
/// Seed sites were reviewed by people for Kagi's list. A hand audit of 50
/// flagged pages (eval/SPAM_AUDIT.md) found every flagged seed-site page was a
/// personal site, mostly blogs carrying AdSense, so the score is not applied
/// to seed sites at all.
pub const seed_threshold: u32 = std.math.maxInt(u32);

pub const Report = struct {
    score: u32,
    words: u32,
    reasons: u32, // bit set of Reason
};

pub const Reason = enum(u5) {
    ad_scripts,
    affiliate,
    link_farm,
    keyword_stuffing,
    spam_terms,
    iframes,
    thin,
    trackers,
};

const spam_terms = [_][]const u8{
    "casino",           "viagra",         "cialis",          "payday loan",    "replica watches",
    "buy followers",    "essay writing service", "escort service", "porn", "betting tips",
    "crypto airdrop",   "forex signals",  "weight loss pills", "cbd gummies",  "keto gummies",
    "seo services",     "backlinks",      "slot gacor",      "togel",          "situs",
};

fn mark(r: *Report, reason: Reason, points: u32) void {
    r.score += points;
    r.reasons |= @as(u32, 1) << @intFromEnum(reason);
}

pub fn score(gpa: std.mem.Allocator, page: *const html.Page) !Report {
    var r: Report = .{ .score = 0, .words = 0, .reasons = 0 };

    if (page.n_ad_scripts > 0) mark(&r, .ad_scripts, @min(6, 3 * page.n_ad_scripts));
    if (page.n_affiliate_links >= 10) mark(&r, .affiliate, 4) else if (page.n_affiliate_links >= 3) mark(&r, .affiliate, 2);
    if (page.n_iframes > 3) mark(&r, .iframes, 1);
    if (page.n_tracker_scripts >= 2) mark(&r, .trackers, 1);

    // Word statistics.
    var counts = std.StringHashMap(u32).init(gpa);
    defer {
        var kit = counts.keyIterator();
        while (kit.next()) |k| gpa.free(k.*);
        counts.deinit();
    }
    var t = tokenizer.Tokenizer.init(page.text);
    var words: u32 = 0;
    var max_count: u32 = 0;
    while (t.next()) |term| {
        words += 1;
        if (term.len < 3 or std.ascii.isDigit(term[0])) continue; // dates and numbers repeat on every index page
        const gop = try counts.getOrPut(term);
        if (!gop.found_existing) {
            gop.key_ptr.* = try gpa.dupe(u8, term);
            gop.value_ptr.* = 0;
        }
        gop.value_ptr.* += 1;
        max_count = @max(max_count, gop.value_ptr.*);
    }
    r.words = words;
    if (words < 50) mark(&r, .thin, 0);
    if (words >= 300 and @as(f32, @floatFromInt(max_count)) / @as(f32, @floatFromInt(words)) > 0.10) mark(&r, .keyword_stuffing, 3);

    const text_len = @max(page.text.len, 1);
    const density = @as(f32, @floatFromInt(page.anchor_chars)) / @as(f32, @floatFromInt(text_len));
    // Home pages of blogs are lists of post links, so link density alone is weak evidence.
    if (density > 0.6 and page.links.len > 80) mark(&r, .link_farm, 1);

    var hits: u32 = 0;
    for (spam_terms) |term| {
        if (std.ascii.indexOfIgnoreCase(page.title, term) != null) hits += 2;
        if (std.ascii.indexOfIgnoreCase(page.text[0..@min(page.text.len, 8192)], term) != null) hits += 1;
    }
    if (hits >= 3) mark(&r, .spam_terms, 4) else if (hits >= 2) mark(&r, .spam_terms, 2);
    return r;
}

pub fn isSpam(r: Report) bool {
    return r.score >= threshold;
}

/// The flag used by the indexer, which knows whether the page came from a seed site.
pub fn isSpamAtDepth(score_value: u32, depth: u8) bool {
    return score_value >= (if (depth == 0) seed_threshold else threshold);
}

pub fn isThin(r: Report) bool {
    return (r.reasons >> @intFromEnum(Reason.thin)) & 1 == 1;
}

test "personal page scores low, content farm scores high" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const personal = try html.parse(a,
        \\<html><head><title>Fixing my bike's rear derailleur</title></head><body><article>
        \\<p>Last weekend the chain kept skipping on the two smallest cogs, so I finally sat down
        \\with a hex key and a cup of tea. It turned out the hanger was bent from when the bike fell
        \\over at the station. I straightened it with a borrowed alignment tool, adjusted the limit
        \\screws and the cable tension, and it shifts cleanly again. Notes for future me: check the
        \\hanger first, the barrel adjuster second, and never trust a quarter turn without a test ride.</p>
        \\</article></body></html>
    , .{});
    const rp = try score(std.testing.allocator, &personal);
    try std.testing.expect(!isSpam(rp));

    const farm = try html.parse(a,
        \\<html><head><title>Best casino bonus 2024 - slot gacor payday loan</title>
        \\<script async src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js"></script>
        \\</head><body><p>casino bonus casino bonus best casino online casino</p>
        \\<a href="https://amzn.to/1">a</a><a href="https://amzn.to/2">b</a><a href="https://amzn.to/3">c</a>
        \\</body></html>
    , .{});
    const rf = try score(std.testing.allocator, &farm);
    try std.testing.expect(isSpam(rf));
}
