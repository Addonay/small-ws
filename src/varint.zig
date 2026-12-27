//! LEB128-style variable-length integers for posting lists.
const std = @import("std");

pub fn put(list: *std.ArrayList(u8), gpa: std.mem.Allocator, value: u64) !void {
    var v = value;
    while (v >= 0x80) {
        try list.append(gpa, @as(u8, @truncate(v)) | 0x80);
        v >>= 7;
    }
    try list.append(gpa, @truncate(v));
}

/// Decodes one varint from `bytes` starting at `pos.*`, advancing `pos`.
pub inline fn get(bytes: []const u8, pos: *usize) u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    while (true) {
        const b = bytes[pos.*];
        pos.* += 1;
        result |= @as(u64, b & 0x7f) << shift;
        if (b < 0x80) return result;
        shift +%= 7;
    }
}

test "round trip" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(gpa);
    const values = [_]u64{ 0, 1, 127, 128, 300, 16383, 16384, 1 << 32, std.math.maxInt(u64) };
    for (values) |v| try put(&list, gpa, v);
    var pos: usize = 0;
    for (values) |v| try std.testing.expectEqual(v, get(list.items, &pos));
    try std.testing.expectEqual(list.items.len, pos);
}
