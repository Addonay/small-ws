//! 64-bit SimHash over word shingles, for near-duplicate detection.
//!
//! Two pages whose fingerprints differ in at most 3 bits are treated as near
//! duplicates (Manku, Jain and Das Sarma, WWW 2007). Lookup uses four 16-bit
//! bands: any pair within 3 bits must agree exactly on at least one band.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");

pub fn fingerprint(text: []const u8) u64 {
    var v: [64]i32 = @splat(0);
    var t = tokenizer.Tokenizer.init(text);
    // Rolling window of the last three raw-token hashes.
    var h1: u64 = 0;
    var h2: u64 = 0;
    var n: usize = 0;
    while (t.nextRaw()) |r| {
        const h = std.hash.Wyhash.hash(0, r.tok);
        n += 1;
        if (n >= 3) {
            const shingle = std.hash.Wyhash.hash(h1 ^ (h2 << 1) ^ (h << 2), "s");
            var bit: u6 = 0;
            while (true) : (bit += 1) {
                if ((shingle >> bit) & 1 == 1) v[bit] += 1 else v[bit] -= 1;
                if (bit == 63) break;
            }
        }
        h1 = h2;
        h2 = h;
    }
    var out: u64 = 0;
    for (v, 0..) |x, i| {
        if (x > 0) out |= @as(u64, 1) << @intCast(i);
    }
    return out;
}

pub fn distance(a: u64, b: u64) u32 {
    return @popCount(a ^ b);
}

/// Finds near duplicates among fingerprints. Returns, for each index, the
/// index of the first earlier document it duplicates, or null.
pub fn findDuplicates(gpa: std.mem.Allocator, fps: []const u64, max_dist: u32) ![]?u32 {
    const out = try gpa.alloc(?u32, fps.len);
    @memset(out, null);
    var bands: [4]std.AutoHashMapUnmanaged(u16, std.ArrayListUnmanaged(u32)) = .{ .{}, .{}, .{}, .{} };
    defer for (&bands) |*b| {
        var it = b.valueIterator();
        while (it.next()) |l| l.deinit(gpa);
        b.deinit(gpa);
    };
    for (fps, 0..) |fp, i| {
        if (fp == 0) continue; // empty text, not a meaningful fingerprint
        var found: ?u32 = null;
        for (0..4) |band| {
            const key: u16 = @truncate(fp >> @intCast(band * 16));
            if (bands[band].get(key)) |list| {
                for (list.items) |cand| {
                    if (distance(fps[cand], fp) <= max_dist) {
                        if (found == null or cand < found.?) found = cand;
                    }
                }
            }
        }
        if (found) |f| {
            out[i] = f;
            continue; // do not index duplicates, so chains point at the original
        }
        for (0..4) |band| {
            const key: u16 = @truncate(fp >> @intCast(band * 16));
            const gop = try bands[band].getOrPut(gpa, key);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            // Cap bucket size so a pathological band value cannot go quadratic.
            if (gop.value_ptr.items.len < 2000) try gop.value_ptr.append(gpa, @intCast(i));
        }
    }
    return out;
}

test "near duplicates are close, different pages are far" {
    const a = "Writing a search engine in Zig is a fun way to learn about inverted indexes, posting lists and ranking functions like BM25. This post walks through the crawler first.";
    const b = "Writing a search engine in Zig is a fun way to learn about inverted indexes, posting lists and ranking functions like BM25. This post walks through the crawler first!  Posted Tuesday.";
    const c = "My sourdough starter died again, so this weekend I am trying a new feeding schedule with rye flour and a warmer spot near the oven.";
    const fa = fingerprint(a);
    const fb = fingerprint(b);
    const fc = fingerprint(c);
    try std.testing.expect(distance(fa, fb) <= 10);
    try std.testing.expect(distance(fa, fc) > 16);
    const dups = try findDuplicates(std.testing.allocator, &.{ fa, fc, fa }, 3);
    defer std.testing.allocator.free(dups);
    try std.testing.expectEqual(@as(?u32, null), dups[0]);
    try std.testing.expectEqual(@as(?u32, null), dups[1]);
    try std.testing.expectEqual(@as(?u32, 0), dups[2]);
}
