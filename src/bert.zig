//! A BERT encoder for queries: WordPiece tokenizer plus the transformer forward
//! pass, enough to run sentence-transformers/all-MiniLM-L6-v2 from its
//! safetensors file with no Python. Mean pooling and L2 normalisation follow
//! the sentence-transformers recipe. `tests/bert_parity.py` checks the output
//! against the reference implementation.
const std = @import("std");
const main = @import("main.zig");
const Allocator = std.mem.Allocator;

extern "c" fn erff(x: f32) f32;

pub const Config = struct {
    hidden: usize = 384,
    layers: usize = 6,
    heads: usize = 12,
    intermediate: usize = 1536,
    max_pos: usize = 512,
    max_seq: usize = 256,
    eps: f32 = 1e-12,
};

const F = []const f32;

const Layer = struct {
    q_w: F,
    q_b: F,
    k_w: F,
    k_b: F,
    v_w: F,
    v_b: F,
    o_w: F,
    o_b: F,
    ln1_g: F,
    ln1_b: F,
    i_w: F,
    i_b: F,
    out_w: F,
    out_b: F,
    ln2_g: F,
    ln2_b: F,
};

pub const Encoder = struct {
    gpa: Allocator,
    cfg: Config,
    map: []align(std.heap.page_size_min) const u8,
    weights: std.heap.ArenaAllocator,
    word: F,
    pos: F,
    tok_type: F,
    ln_g: F,
    ln_b: F,
    layers: []Layer,
    vocab: std.StringHashMapUnmanaged(u32),
    vocab_data: []u8,
    unk: u32,
    cls: u32,
    sep: u32,

    pub fn load(gpa: Allocator, dir_path: []const u8) !*Encoder {
        var dir = try std.fs.cwd().openDir(dir_path, .{});
        defer dir.close();
        const e = try gpa.create(Encoder);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.cfg = .{};
        try e.loadConfig(dir);

        // Vocabulary: one token per line, id = line number.
        e.vocab_data = try dir.readFileAlloc(gpa, "vocab.txt", 8 << 20);
        e.vocab = .{};
        var it = std.mem.splitScalar(u8, e.vocab_data, '\n');
        var id: u32 = 0;
        while (it.next()) |raw| : (id += 1) {
            const t = std.mem.trimRight(u8, raw, "\r");
            if (t.len == 0 and it.peek() == null) break;
            const gop = try e.vocab.getOrPut(gpa, t);
            if (!gop.found_existing) gop.value_ptr.* = id;
        }
        e.unk = e.vocab.get("[UNK]") orelse return error.BadVocab;
        e.cls = e.vocab.get("[CLS]") orelse return error.BadVocab;
        e.sep = e.vocab.get("[SEP]") orelse return error.BadVocab;

        // Weights.
        const file = try dir.openFile("model.safetensors", .{});
        defer file.close();
        const size = (try file.stat()).size;
        e.map = try std.posix.mmap(null, size, std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);
        const hlen = std.mem.readInt(u64, e.map[0..8], .little);
        const header = e.map[8 .. 8 + hlen];
        const data = e.map[8 + hlen ..];
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), header, .{});
        const T = struct {
            obj: std.json.ObjectMap,
            data: []const u8,
            gpa: Allocator,
            /// Copies the tensor into aligned memory so the matmuls can use vector loads.
            fn get(self: @This(), name: []const u8, numel: usize) !F {
                var buf: [128]u8 = undefined;
                const v = self.obj.get(name) orelse self.obj.get(std.fmt.bufPrint(&buf, "bert.{s}", .{name}) catch unreachable) orelse {
                    std.debug.print("missing tensor {s}\n", .{name});
                    return error.MissingTensor;
                };
                if (!std.mem.eql(u8, v.object.get("dtype").?.string, "F32")) return error.UnsupportedDtype;
                const offs = v.object.get("data_offsets").?.array.items;
                const s: usize = @intCast(offs[0].integer);
                const en: usize = @intCast(offs[1].integer);
                if (en - s != numel * 4) {
                    std.debug.print("tensor {s}: expected {d} floats, found {d}\n", .{ name, numel, (en - s) / 4 });
                    return error.ShapeMismatch;
                }
                const out = try self.gpa.alloc(f32, numel);
                @memcpy(std.mem.sliceAsBytes(out), self.data[s..en]);
                return out;
            }
        };
        e.weights = std.heap.ArenaAllocator.init(gpa);
        const t = T{ .obj = parsed.object, .data = data, .gpa = e.weights.allocator() };
        const c = e.cfg;
        const vocab_size = id;
        e.word = try t.get("embeddings.word_embeddings.weight", vocab_size * c.hidden);
        e.pos = try t.get("embeddings.position_embeddings.weight", c.max_pos * c.hidden);
        e.tok_type = try t.get("embeddings.token_type_embeddings.weight", 2 * c.hidden);
        e.ln_g = try t.get("embeddings.LayerNorm.weight", c.hidden);
        e.ln_b = try t.get("embeddings.LayerNorm.bias", c.hidden);
        e.layers = try gpa.alloc(Layer, c.layers);
        for (e.layers, 0..) |*l, i| {
            var nb: [128]u8 = undefined;
            const H = c.hidden;
            const I = c.intermediate;
            l.q_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.query.weight", .{i}), H * H);
            l.q_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.query.bias", .{i}), H);
            l.k_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.key.weight", .{i}), H * H);
            l.k_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.key.bias", .{i}), H);
            l.v_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.value.weight", .{i}), H * H);
            l.v_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.self.value.bias", .{i}), H);
            l.o_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.output.dense.weight", .{i}), H * H);
            l.o_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.output.dense.bias", .{i}), H);
            l.ln1_g = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.output.LayerNorm.weight", .{i}), H);
            l.ln1_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.attention.output.LayerNorm.bias", .{i}), H);
            l.i_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.intermediate.dense.weight", .{i}), I * H);
            l.i_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.intermediate.dense.bias", .{i}), I);
            l.out_w = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.output.dense.weight", .{i}), H * I);
            l.out_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.output.dense.bias", .{i}), H);
            l.ln2_g = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.output.LayerNorm.weight", .{i}), H);
            l.ln2_b = try t.get(try std.fmt.bufPrint(&nb, "encoder.layer.{d}.output.LayerNorm.bias", .{i}), H);
        }
        return e;
    }

    fn loadConfig(e: *Encoder, dir: std.fs.Dir) !void {
        const data = dir.readFileAlloc(e.gpa, "config.json", 1 << 20) catch return;
        defer e.gpa.free(data);
        var arena = std.heap.ArenaAllocator.init(e.gpa);
        defer arena.deinit();
        const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), data, .{}) catch return;
        const o = v.object;
        if (o.get("hidden_size")) |x| e.cfg.hidden = @intCast(x.integer);
        if (o.get("num_hidden_layers")) |x| e.cfg.layers = @intCast(x.integer);
        if (o.get("num_attention_heads")) |x| e.cfg.heads = @intCast(x.integer);
        if (o.get("intermediate_size")) |x| e.cfg.intermediate = @intCast(x.integer);
        if (o.get("max_position_embeddings")) |x| e.cfg.max_pos = @intCast(x.integer);
        if (o.get("layer_norm_eps")) |x| e.cfg.eps = switch (x) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => e.cfg.eps,
        };
    }

    pub fn deinit(e: *Encoder) void {
        e.weights.deinit();
        std.posix.munmap(e.map);
        e.vocab.deinit(e.gpa);
        e.gpa.free(e.vocab_data);
        e.gpa.free(e.layers);
        e.gpa.destroy(e);
    }

    // ------------------------------------------------------------ tokenizer

    /// BertTokenizer (uncased) followed by WordPiece. Returns ids with
    /// [CLS] ... [SEP], truncated to max_seq.
    pub fn tokenize(e: *const Encoder, gpa: Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(gpa);
        try ids.append(gpa, e.cls);
        // Basic tokenization into words, written into a normalised buffer.
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(gpa);
        var words: std.ArrayList([2]usize) = .empty;
        defer words.deinit(gpa);
        var word_start: ?usize = null;
        const view = std.unicode.Utf8View.init(text) catch std.unicode.Utf8View.initUnchecked(text);
        var cps = view.iterator();
        while (cps.nextCodepoint()) |cp0| {
            if (cp0 == 0 or cp0 == 0xFFFD or isControl(cp0)) continue;
            if (isWhitespace(cp0)) {
                if (word_start) |s| try words.append(gpa, .{ s, norm.items.len });
                word_start = null;
                continue;
            }
            const cp = stripAccent(toLower(cp0));
            if (cp == 0) continue; // combining mark
            if (isPunct(cp) or isCjk(cp)) {
                if (word_start) |s| try words.append(gpa, .{ s, norm.items.len });
                const s = norm.items.len;
                try appendCp(gpa, &norm, cp);
                try words.append(gpa, .{ s, norm.items.len });
                word_start = null;
                continue;
            }
            if (word_start == null) word_start = norm.items.len;
            try appendCp(gpa, &norm, cp);
        }
        if (word_start) |s| try words.append(gpa, .{ s, norm.items.len });

        // WordPiece: greedy longest match first.
        var piece: std.ArrayList(u8) = .empty;
        defer piece.deinit(gpa);
        for (words.items) |span| {
            if (ids.items.len >= e.cfg.max_seq - 1) break;
            const w = norm.items[span[0]..span[1]];
            if (std.unicode.utf8CountCodepoints(w) catch w.len > 100) {
                try ids.append(gpa, e.unk);
                continue;
            }
            var start: usize = 0;
            var sub: std.ArrayList(u32) = .empty;
            defer sub.deinit(gpa);
            var bad = false;
            while (start < w.len) {
                var end = w.len;
                var found: ?u32 = null;
                while (end > start) {
                    piece.clearRetainingCapacity();
                    if (start > 0) try piece.appendSlice(gpa, "##");
                    try piece.appendSlice(gpa, w[start..end]);
                    if (e.vocab.get(piece.items)) |tid| {
                        found = tid;
                        break;
                    }
                    end -= 1;
                    while (end > start and (w[end] & 0xC0) == 0x80) end -= 1; // stay on codepoint boundaries
                }
                if (found == null) {
                    bad = true;
                    break;
                }
                try sub.append(gpa, found.?);
                start = end;
            }
            if (bad) {
                try ids.append(gpa, e.unk);
            } else {
                for (sub.items) |s| {
                    if (ids.items.len >= e.cfg.max_seq - 1) break;
                    try ids.append(gpa, s);
                }
            }
        }
        try ids.append(gpa, e.sep);
        return ids.toOwnedSlice(gpa);
    }

    // ------------------------------------------------------------ forward pass

    /// Returns the unit-length sentence embedding. Caller frees.
    pub fn embed(e: *const Encoder, gpa: Allocator, text: []const u8) ![]f32 {
        const ids = try e.tokenize(gpa, text);
        defer gpa.free(ids);
        return e.embedIds(gpa, ids);
    }

    pub fn embedIds(e: *const Encoder, gpa: Allocator, ids: []const u32) ![]f32 {
        const c = e.cfg;
        const n = ids.len;
        const H = c.hidden;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const x = try a.alloc(f32, n * H);
        for (ids, 0..) |id, i| {
            const row = x[i * H ..][0..H];
            for (row, 0..) |*v, j| v.* = e.word[id * H + j] + e.pos[i * H + j] + e.tok_type[j];
            layerNorm(row, e.ln_g, e.ln_b, c.eps);
        }
        const q = try a.alloc(f32, n * H);
        const k = try a.alloc(f32, n * H);
        const v = try a.alloc(f32, n * H);
        const ctx = try a.alloc(f32, n * H);
        const tmp = try a.alloc(f32, n * H);
        const inter = try a.alloc(f32, n * c.intermediate);
        const scores = try a.alloc(f32, n);
        const dh = H / c.heads;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        for (e.layers) |*l| {
            linear(q, x, l.q_w, l.q_b, n, H, H);
            linear(k, x, l.k_w, l.k_b, n, H, H);
            linear(v, x, l.v_w, l.v_b, n, H, H);
            for (0..c.heads) |h| {
                const off = h * dh;
                for (0..n) |i| {
                    var mx: f32 = -std.math.inf(f32);
                    for (0..n) |j| {
                        var s: f32 = 0;
                        for (0..dh) |d| s += q[i * H + off + d] * k[j * H + off + d];
                        scores[j] = s * scale;
                        mx = @max(mx, scores[j]);
                    }
                    var sum: f32 = 0;
                    for (scores[0..n]) |*s| {
                        s.* = @exp(s.* - mx);
                        sum += s.*;
                    }
                    const out = ctx[i * H + off ..][0..dh];
                    @memset(out, 0);
                    for (0..n) |j| {
                        const p = scores[j] / sum;
                        for (0..dh) |d| out[d] += p * v[j * H + off + d];
                    }
                }
            }
            linear(tmp, ctx, l.o_w, l.o_b, n, H, H);
            for (0..n) |i| {
                const row = x[i * H ..][0..H];
                for (row, tmp[i * H ..][0..H]) |*r, t| r.* += t;
                layerNorm(row, l.ln1_g, l.ln1_b, c.eps);
            }
            linear(inter, x, l.i_w, l.i_b, n, H, c.intermediate);
            for (inter) |*u| u.* = 0.5 * u.* * (1.0 + erff(u.* * std.math.sqrt1_2));
            linear(tmp, inter, l.out_w, l.out_b, n, c.intermediate, H);
            for (0..n) |i| {
                const row = x[i * H ..][0..H];
                for (row, tmp[i * H ..][0..H]) |*r, t| r.* += t;
                layerNorm(row, l.ln2_g, l.ln2_b, c.eps);
            }
        }
        // Mean pooling, then L2 normalisation.
        const out = try gpa.alloc(f32, H);
        @memset(out, 0);
        for (0..n) |i| for (out, x[i * H ..][0..H]) |*o, xv| {
            o.* += xv;
        };
        var norm: f32 = 0;
        for (out) |*o| {
            o.* /= @floatFromInt(n);
            norm += o.* * o.*;
        }
        norm = @sqrt(norm);
        if (norm > 0) for (out) |*o| {
            o.* /= norm;
        };
        return out;
    }
};

/// y[n x out] = x[n x in] * W^T + b, with W stored row-major as [out x in].
/// The loop runs over weight rows on the outside so each row is read from
/// memory once and reused for every token: the weights (88 MB) do not fit in
/// cache, the activations do.
fn linear(y: []f32, x: []const f32, w: F, b: F, n: usize, in: usize, out: usize) void {
    const V = 16;
    for (0..out) |o| {
        const wr = w[o * in ..][0..in];
        for (0..n) |i| {
            const xr = x[i * in ..][0..in];
            var acc: @Vector(V, f32) = @splat(0);
            var j: usize = 0;
            while (j + V <= in) : (j += V) {
                const xv: @Vector(V, f32) = xr[j..][0..V].*;
                const wv: @Vector(V, f32) = wr[j..][0..V].*;
                acc += xv * wv;
            }
            var s = @reduce(.Add, acc);
            while (j < in) : (j += 1) s += xr[j] * wr[j];
            y[i * out + o] = s + b[o];
        }
    }
}

fn layerNorm(row: []f32, g: F, b: F, eps: f32) void {
    var mean: f32 = 0;
    for (row) |v| mean += v;
    mean /= @floatFromInt(row.len);
    var varsum: f32 = 0;
    for (row) |v| varsum += (v - mean) * (v - mean);
    const inv = 1.0 / @sqrt(varsum / @as(f32, @floatFromInt(row.len)) + eps);
    for (row, 0..) |*v, i| v.* = (v.* - mean) * inv * g[i] + b[i];
}

fn appendCp(gpa: Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return;
    try out.appendSlice(gpa, buf[0..n]);
}

fn isWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0xA0 or cp == 0x1680 or
        (cp >= 0x2000 and cp <= 0x200A) or cp == 0x202F or cp == 0x205F or cp == 0x3000;
}

fn isControl(cp: u21) bool {
    if (cp == '\t' or cp == '\n' or cp == '\r') return false;
    return cp < 0x20 or (cp >= 0x7F and cp < 0xA0) or cp == 0x200B or cp == 0x200C or cp == 0x200D or cp == 0xFEFF;
}

fn isPunct(cp: u21) bool {
    if ((cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)) return true;
    return (cp >= 0x2010 and cp <= 0x2027) or (cp >= 0x2030 and cp <= 0x205E) or (cp >= 0x3001 and cp <= 0x3003) or
        (cp >= 0x3008 and cp <= 0x3011) or cp == 0xA1 or cp == 0xA7 or cp == 0xAB or cp == 0xB6 or cp == 0xB7 or cp == 0xBB or cp == 0xBF or
        (cp >= 0xFF01 and cp <= 0xFF0F);
}

fn isCjk(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x20000 and cp <= 0x2A6DF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or (cp >= 0x2F800 and cp <= 0x2FA1F);
}

fn toLower(cp: u21) u21 {
    if (cp < 0x80) return std.ascii.toLower(@intCast(cp));
    if ((cp >= 0xC0 and cp <= 0xDE) and cp != 0xD7) return cp + 0x20;
    if (cp >= 0x100 and cp <= 0x17F) {
        // Latin Extended-A: mostly upper/lower pairs at even/odd code points.
        if ((cp >= 0x139 and cp <= 0x148) or (cp >= 0x179 and cp <= 0x17E)) return if (cp % 2 == 1) cp + 1 else cp;
        if (cp == 0x178) return 0xFF;
        return if (cp % 2 == 0 and cp != 0x138) cp + 1 else cp;
    }
    if (cp >= 0x391 and cp <= 0x3A9 and cp != 0x3A2) return cp + 0x20; // Greek
    if (cp >= 0x410 and cp <= 0x42F) return cp + 0x20; // Cyrillic
    if (cp >= 0x400 and cp <= 0x40F) return cp + 0x50;
    return cp;
}

/// NFD + drop combining marks, for the Latin letters BERT's uncased
/// tokenizer meets in practice. Returns 0 for a lone combining mark.
fn stripAccent(cp: u21) u21 {
    if (cp >= 0x300 and cp <= 0x36F) return 0;
    if (cp < 0xC0 or cp > 0x17F) return cp;
    const latin1 = "aaaaaaaceeeeiiiidnooooo/ouuuuyts" ++ "aaaaaaaceeeeiiiidnooooo/ouuuuyty";
    if (cp <= 0xFF) {
        const c = latin1[cp - 0xC0];
        // Letters with no decomposition keep their code point: Æ æ Ð ð Ø ø Þ þ ß ×÷
        return switch (cp) {
            0xC6, 0xE6, 0xD0, 0xF0, 0xD8, 0xF8, 0xDE, 0xFE, 0xDF, 0xD7, 0xF7 => cp,
            else => c,
        };
    }
    const ext_a = "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiiijjjjkkklllllllllnnnnnnnnnooooooooorrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzzs";
    const idx = cp - 0x100;
    if (idx >= ext_a.len) return cp;
    // Code points with no canonical decomposition stay as they are.
    return switch (cp) {
        0x110, 0x111, 0x126, 0x127, 0x131, 0x132, 0x133, 0x138, 0x13F, 0x140, 0x141, 0x142, 0x149, 0x14A, 0x14B, 0x152, 0x153, 0x166, 0x167, 0x17F => cp,
        else => ext_a[idx],
    };
}

pub fn cmd(gpa: Allocator, args: *main.Args) !void {
    var model: ?[]const u8 = null;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var show_ids = false;
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--model")) {
            model = args.value(a);
        } else if (std.mem.eql(u8, a, "--ids")) {
            show_ids = true;
        } else {
            if (text.items.len > 0) try text.append(gpa, ' ');
            try text.appendSlice(gpa, a);
        }
    }
    const enc = try Encoder.load(gpa, model orelse main.fatal("embed needs --model DIR", .{}));
    defer enc.deinit();
    var buf: [4096]u8 = undefined;
    var stdout = std.fs.File.stdout().writer(&buf);
    const w = &stdout.interface;
    const ids = try enc.tokenize(gpa, text.items);
    defer gpa.free(ids);
    const t0 = std.time.nanoTimestamp();
    const v = try enc.embedIds(gpa, ids);
    defer gpa.free(v);
    const us = @divTrunc(std.time.nanoTimestamp() - t0, 1000);
    try w.writeAll("{\"ids\":[");
    for (ids, 0..) |id, i| try w.print("{s}{d}", .{ if (i > 0) "," else "", id });
    try w.writeAll("],\"embedding\":[");
    for (v, 0..) |x, i| try w.print("{s}{d:.7}", .{ if (i > 0) "," else "", x });
    try w.print("],\"micros\":{d}}}\n", .{us});
    try w.flush();
}
