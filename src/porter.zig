//! The Porter stemming algorithm, following Martin Porter's reference C
//! implementation (tartarus.org/martin/PorterStemmer). Checked against NLTK's
//! PorterStemmer in MARTIN_EXTENSIONS mode by `eval/check_porter.py`.
const std = @import("std");

const Stemmer = struct {
    b: []u8,
    k: isize,
    j: isize = 0,

    fn at(s: *Stemmer, i: isize) u8 {
        return s.b[@intCast(i)];
    }

    fn cons(s: *Stemmer, i: isize) bool {
        return switch (s.at(i)) {
            'a', 'e', 'i', 'o', 'u' => false,
            'y' => if (i == 0) true else !s.cons(i - 1),
            else => true,
        };
    }

    /// Number of consonant-vowel sequences between 0 and j.
    fn m(s: *Stemmer) u32 {
        var n: u32 = 0;
        var i: isize = 0;
        while (true) {
            if (i > s.j) return n;
            if (!s.cons(i)) break;
            i += 1;
        }
        i += 1;
        while (true) {
            while (true) {
                if (i > s.j) return n;
                if (s.cons(i)) break;
                i += 1;
            }
            i += 1;
            n += 1;
            while (true) {
                if (i > s.j) return n;
                if (!s.cons(i)) break;
                i += 1;
            }
            i += 1;
        }
    }

    fn vowelInStem(s: *Stemmer) bool {
        var i: isize = 0;
        while (i <= s.j) : (i += 1) if (!s.cons(i)) return true;
        return false;
    }

    fn doublec(s: *Stemmer, j: isize) bool {
        if (j < 1) return false;
        if (s.at(j) != s.at(j - 1)) return false;
        return s.cons(j);
    }

    fn cvc(s: *Stemmer, i: isize) bool {
        if (i < 2 or !s.cons(i) or s.cons(i - 1) or !s.cons(i - 2)) return false;
        const ch = s.at(i);
        return !(ch == 'w' or ch == 'x' or ch == 'y');
    }

    fn ends(s: *Stemmer, suffix: []const u8) bool {
        const len: isize = @intCast(suffix.len);
        if (len > s.k + 1) return false;
        const start: usize = @intCast(s.k - len + 1);
        if (!std.mem.eql(u8, s.b[start .. start + suffix.len], suffix)) return false;
        s.j = s.k - len;
        return true;
    }

    fn setTo(s: *Stemmer, str: []const u8) void {
        const start: usize = @intCast(s.j + 1);
        @memcpy(s.b[start .. start + str.len], str);
        s.k = s.j + @as(isize, @intCast(str.len));
    }

    fn r(s: *Stemmer, str: []const u8) void {
        if (s.m() > 0) s.setTo(str);
    }

    fn step1ab(s: *Stemmer) void {
        if (s.at(s.k) == 's') {
            if (s.ends("sses")) {
                s.k -= 2;
            } else if (s.ends("ies")) {
                s.setTo("i");
            } else if (s.at(s.k - 1) != 's') {
                s.k -= 1;
            }
        }
        if (s.ends("eed")) {
            if (s.m() > 0) s.k -= 1;
        } else if ((s.ends("ed") or s.ends("ing")) and s.vowelInStem()) {
            s.k = s.j;
            if (s.ends("at")) {
                s.setTo("ate");
            } else if (s.ends("bl")) {
                s.setTo("ble");
            } else if (s.ends("iz")) {
                s.setTo("ize");
            } else if (s.doublec(s.k)) {
                s.k -= 1;
                const ch = s.at(s.k);
                if (ch == 'l' or ch == 's' or ch == 'z') s.k += 1;
            } else if (s.m() == 1 and s.cvc(s.k)) {
                s.setTo("e");
            }
        }
    }

    fn step1c(s: *Stemmer) void {
        if (s.ends("y") and s.vowelInStem()) s.b[@intCast(s.k)] = 'i';
    }

    const Pair = struct { []const u8, []const u8 };

    fn tryPairs(s: *Stemmer, pairs: []const Pair) void {
        for (pairs) |p| {
            if (s.ends(p[0])) {
                s.r(p[1]);
                return;
            }
        }
    }

    fn step2(s: *Stemmer) void {
        if (s.k < 1) return;
        switch (s.at(s.k - 1)) {
            'a' => s.tryPairs(&.{ .{ "ational", "ate" }, .{ "tional", "tion" } }),
            'c' => s.tryPairs(&.{ .{ "enci", "ence" }, .{ "anci", "ance" } }),
            'e' => s.tryPairs(&.{.{ "izer", "ize" }}),
            'l' => s.tryPairs(&.{ .{ "bli", "ble" }, .{ "alli", "al" }, .{ "entli", "ent" }, .{ "eli", "e" }, .{ "ousli", "ous" } }),
            'o' => s.tryPairs(&.{ .{ "ization", "ize" }, .{ "ation", "ate" }, .{ "ator", "ate" } }),
            's' => s.tryPairs(&.{ .{ "alism", "al" }, .{ "iveness", "ive" }, .{ "fulness", "ful" }, .{ "ousness", "ous" } }),
            't' => s.tryPairs(&.{ .{ "aliti", "al" }, .{ "iviti", "ive" }, .{ "biliti", "ble" } }),
            'g' => s.tryPairs(&.{.{ "logi", "log" }}),
            else => {},
        }
    }

    fn step3(s: *Stemmer) void {
        switch (s.at(s.k)) {
            'e' => s.tryPairs(&.{ .{ "icate", "ic" }, .{ "ative", "" }, .{ "alize", "al" } }),
            'i' => s.tryPairs(&.{.{ "iciti", "ic" }}),
            'l' => s.tryPairs(&.{ .{ "ical", "ic" }, .{ "ful", "" } }),
            's' => s.tryPairs(&.{.{ "ness", "" }}),
            else => {},
        }
    }

    fn step4(s: *Stemmer) void {
        if (s.k < 1) return;
        const found = switch (s.at(s.k - 1)) {
            'a' => s.ends("al"),
            'c' => s.ends("ance") or s.ends("ence"),
            'e' => s.ends("er"),
            'i' => s.ends("ic"),
            'l' => s.ends("able") or s.ends("ible"),
            'n' => s.ends("ant") or s.ends("ement") or s.ends("ment") or s.ends("ent"),
            'o' => blk: {
                if (s.ends("ion") and s.j >= 0 and (s.at(s.j) == 's' or s.at(s.j) == 't')) break :blk true;
                break :blk s.ends("ou");
            },
            's' => s.ends("ism"),
            't' => s.ends("ate") or s.ends("iti"),
            'u' => s.ends("ous"),
            'v' => s.ends("ive"),
            'z' => s.ends("ize"),
            else => false,
        };
        if (!found) return;
        if (s.m() > 1) s.k = s.j;
    }

    fn step5(s: *Stemmer) void {
        s.j = s.k;
        if (s.at(s.k) == 'e') {
            const a = s.m();
            if (a > 1 or (a == 1 and !s.cvc(s.k - 1))) s.k -= 1;
        }
        if (s.at(s.k) == 'l' and s.doublec(s.k) and s.m() > 1) s.k -= 1;
    }
};

/// Stems a lower-case ASCII word in place and returns the stem (a prefix of
/// `word`). Words of one or two letters are returned unchanged.
pub fn stem(word: []u8) []u8 {
    if (word.len <= 2) return word;
    var s = Stemmer{ .b = word, .k = @intCast(word.len - 1) };
    s.step1ab();
    if (s.k > 0) {
        s.step1c();
        s.step2();
        s.step3();
        s.step4();
        s.step5();
    }
    return word[0..@intCast(s.k + 1)];
}

test "porter reference examples" {
    const cases = [_][2][]const u8{
        .{ "caresses", "caress" },     .{ "ponies", "poni" },         .{ "ties", "ti" },
        .{ "caress", "caress" },       .{ "cats", "cat" },            .{ "feed", "feed" },
        .{ "agreed", "agre" },         .{ "plastered", "plaster" },   .{ "bled", "bled" },
        .{ "motoring", "motor" },      .{ "sing", "sing" },           .{ "conflated", "conflat" },
        .{ "troubled", "troubl" },     .{ "sized", "size" },          .{ "hopping", "hop" },
        .{ "tanned", "tan" },          .{ "falling", "fall" },        .{ "hissing", "hiss" },
        .{ "fizzed", "fizz" },         .{ "failing", "fail" },        .{ "filing", "file" },
        .{ "happy", "happi" },         .{ "sky", "sky" },             .{ "relational", "relat" },
        .{ "conditional", "condit" },  .{ "rational", "ration" },     .{ "valenci", "valenc" },
        .{ "digitizer", "digit" },     .{ "conformabli", "conform" }, .{ "radicalli", "radic" },
        .{ "generalization", "gener" }, .{ "oscillator", "oscil" },   .{ "hopefulness", "hope" },
        .{ "formality", "formal" },    .{ "electriciti", "electr" },  .{ "electrical", "electr" },
        .{ "goodness", "good" },       .{ "revival", "reviv" },       .{ "allowance", "allow" },
        .{ "inference", "infer" },     .{ "airliner", "airlin" },     .{ "adjustable", "adjust" },
        .{ "defensible", "defens" },   .{ "replacement", "replac" },  .{ "adoption", "adopt" },
        .{ "communism", "commun" },    .{ "activate", "activ" },      .{ "effective", "effect" },
        .{ "probate", "probat" },      .{ "rate", "rate" },           .{ "controll", "control" },
        .{ "roll", "roll" },           .{ "search", "search" },       .{ "searching", "search" },
        .{ "engines", "engin" },       .{ "crawling", "crawl" },      .{ "is", "is" },
    };
    for (cases) |c| {
        var buf: [64]u8 = undefined;
        @memcpy(buf[0..c[0].len], c[0]);
        try std.testing.expectEqualStrings(c[1], stem(buf[0..c[0].len]));
    }
}
