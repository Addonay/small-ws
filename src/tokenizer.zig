//! Turns text into index terms: split on anything that is not a letter or
//! digit, lower-case ASCII, drop apostrophes inside words, drop stopwords,
//! Porter-stem plain ASCII words. Non-ASCII letters (é, ß, CJK) stay part of
//! a token so non-English words are still searchable, just not stemmed.
const std = @import("std");
const porter = @import("porter.zig");

pub const max_token_len = 40;

const stopword_list = [_][]const u8{
    "a",     "about",   "above", "after",  "again", "against", "all",   "am",    "an",    "and",
    "any",   "are",     "as",    "at",     "be",    "because", "been",  "before", "being", "below",
    "between", "both",  "but",   "by",     "can",   "could",   "did",   "do",    "does",  "doing",
    "down",  "during",  "each",  "few",    "for",   "from",    "further", "had", "has",   "have",
    "having", "he",     "her",   "here",   "hers",  "herself", "him",   "himself", "his", "how",
    "i",     "if",      "in",    "into",   "is",    "it",      "its",   "itself", "just", "me",
    "more",  "most",    "my",    "myself", "no",    "nor",     "not",   "now",   "of",    "off",
    "on",    "once",    "only",  "or",     "other", "our",     "ours",  "ourselves", "out", "over",
    "own",   "same",    "she",   "should", "so",    "some",    "such",  "than",  "that",  "the",
    "their", "theirs",  "them",  "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to",    "too",   "under",  "until", "up",      "very",  "was",   "we",    "were",
    "what",  "when",    "where", "which",  "while", "who",     "whom",  "why",   "will",  "with",
    "would", "you",     "your",  "yours",  "yourself", "yourselves", "s", "t",  "d",     "ll",
    "m",     "re",      "ve",    "also",   "us",    "get",     "got",   "one",   "like",  "us",
};

const StopSet = std.StaticStringMap(void);
const stopwords = blk: {
    @setEvalBranchQuota(20000);
    var kvs: [stopword_list.len]struct { []const u8 } = undefined;
    for (stopword_list, 0..) |w, i| kvs[i] = .{w};
    break :blk StopSet.initComptime(kvs);
};

pub fn isStopword(w: []const u8) bool {
    return stopwords.has(w);
}

/// Iterates raw tokens (lower-cased, apostrophes removed) over `text`.
/// Each returned slice is only valid until the next call.
pub const Tokenizer = struct {
    text: []const u8,
    pos: usize = 0,
    buf: [max_token_len * 2]u8 = undefined,

    pub fn init(text: []const u8) Tokenizer {
        return .{ .text = text };
    }

    fn isWordByte(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c >= 0x80;
    }

    /// Returns the next raw token and the byte offset where it started.
    pub fn nextRaw(self: *Tokenizer) ?struct { tok: []u8, start: usize } {
        const t = self.text;
        while (true) {
            while (self.pos < t.len and !isWordByte(t[self.pos])) self.pos += 1;
            if (self.pos >= t.len) return null;
            const start = self.pos;
            var n: usize = 0;
            var too_long = false;
            while (self.pos < t.len) {
                const c = t[self.pos];
                // Apostrophe inside a word: ' or U+2019 (E2 80 99).
                if (c == '\'' and n > 0 and self.pos + 1 < t.len and std.ascii.isAlphabetic(t[self.pos + 1])) {
                    self.pos += 1;
                    continue;
                }
                if (c == 0xE2 and self.pos + 3 < t.len and t[self.pos + 1] == 0x80 and t[self.pos + 2] == 0x99 and std.ascii.isAlphabetic(t[self.pos + 3])) {
                    self.pos += 3;
                    continue;
                }
                // Typographic punctuation in U+2000..U+206F (dashes, quotes, ellipsis) ends a token.
                if (c == 0xE2 and self.pos + 1 < t.len and t[self.pos + 1] == 0x80) break;
                if (c == 0xC2 and self.pos + 1 < t.len and (t[self.pos + 1] == 0xA0 or t[self.pos + 1] == 0xB7 or t[self.pos + 1] == 0xAB or t[self.pos + 1] == 0xBB)) break;
                if (!isWordByte(c)) break;
                if (n < self.buf.len) {
                    self.buf[n] = std.ascii.toLower(c);
                    n += 1;
                } else too_long = true;
                self.pos += 1;
            }
            if (self.pos == start) {
                // Started on punctuation encoded as a multi-byte sequence: skip it.
                self.pos += if (t[start] == 0xE2) @min(3, t.len - start) else @min(2, t.len - start);
                continue;
            }
            if (too_long or n > max_token_len) continue;
            if (n == 0) continue;
            return .{ .tok = self.buf[0..n], .start = start };
        }
    }

    /// Returns the next index term (stopwords removed, stemmed), or null.
    pub fn next(self: *Tokenizer) ?[]u8 {
        while (self.nextRaw()) |r| {
            if (normalizeTerm(r.tok)) |term| return term;
        }
        return null;
    }
};

/// Turns a raw lower-case token into an index term in place.
/// Returns null for stopwords.
pub fn normalizeTerm(tok: []u8) ?[]u8 {
    if (isStopword(tok)) return null;
    for (tok) |c| if (!std.ascii.isLower(c)) return tok; // digits or non-ASCII: keep as is
    return porter.stem(tok);
}

const testing = std.testing;

test "tokenize and stem" {
    var t = Tokenizer.init("The crawler's  politeness: it READS robots.txt\u{2014}and doesn\u{2019}t hammer servers! Café 2024 x86_64");
    const want = [_][]const u8{ "crawler", "polit", "read", "robot", "txt", "doesnt", "hammer", "server", "café", "2024", "x86", "64" };
    var i: usize = 0;
    while (t.next()) |term| : (i += 1) {
        try testing.expect(i < want.len);
        try testing.expectEqualStrings(want[i], term);
    }
    try testing.expectEqual(want.len, i);
}
