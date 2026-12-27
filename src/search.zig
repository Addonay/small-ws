//! Query side: open an index with mmap, score with BM25F, optionally rerank
//! the top candidates with sentence embeddings, and build snippets.
const std = @import("std");
const fmt = @import("index_format.zig");
const tokenizer = @import("tokenizer.zig");
const varint = @import("varint.zig");
const main = @import("main.zig");

const Allocator = std.mem.Allocator;

pub const Params = struct {
    k1: f32 = 1.2,
    b: f32 = 0.75,
    /// Weight of the link prior: score *= 1 + prior_weight * prior.
    prior_weight: f32 = 0.0,
    /// Results per host in the final list (0 = no limit).
    max_per_host: u32 = 2,
    /// BM25 candidates handed to the reranker.
    rerank_depth: u32 = 50,
    /// Final score = alpha * bm25_norm + (1 - alpha) * cosine_norm.
    /// 0.3 is what two-fold cross-validation picked on the judged queries.
    alpha: f32 = 0.3,
};

pub const Doc = struct {
    url: []const u8,
    title: []const u8,
    host: []const u8,
    description: []const u8,
    text: []const u8,
};

pub const Hit = struct {
    doc: u32,
    score: f32,
    bm25: f32,
    cosine: f32 = 0,
    /// 1-based rank in the BM25 list before reranking (0 = not ranked by BM25).
    bm25_rank: u32 = 0,
};

pub const Index = struct {
    data: []align(std.heap.page_size_min) const u8,
    hdr: fmt.Header,
    doc_offsets: []const u64,
    doc_store: []const u8,
    doc_len: []const f32,
    doc_prior: []const f32,
    term_offsets: []const u32,
    term_bytes: []const u8,
    term_df: []const u32,
    post_offsets: []const u64,
    postings: []const u8,
    embeddings: []const f16,

    pub fn open(path: []const u8) !Index {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const size = (try file.stat()).size;
        if (size < fmt.header_size) return error.NotAnIndex;
        const data = try std.posix.mmap(null, size, std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);
        var hdr: fmt.Header = undefined;
        @memcpy(std.mem.asBytes(&hdr), data[0..@sizeOf(fmt.Header)]);
        if (!std.mem.eql(u8, &hdr.magic, fmt.magic)) return error.NotAnIndex;
        const nd: usize = hdr.n_docs;
        const nt: usize = hdr.n_terms;
        return .{
            .data = data,
            .hdr = hdr,
            .doc_offsets = sliceAt(u64, data, hdr.doc_offsets, nd + 1),
            .doc_store = data[hdr.doc_store..hdr.doc_len],
            .doc_len = sliceAt(f32, data, hdr.doc_len, nd),
            .doc_prior = sliceAt(f32, data, hdr.doc_prior, nd),
            .term_offsets = sliceAt(u32, data, hdr.term_offsets, nt + 1),
            .term_bytes = data[hdr.term_bytes..hdr.term_df],
            .term_df = sliceAt(u32, data, hdr.term_df, nt),
            .post_offsets = sliceAt(u64, data, hdr.post_offsets, nt + 1),
            .postings = data[hdr.postings..],
            .embeddings = if (hdr.emb_dim > 0) sliceAt(f16, data, hdr.embeddings, nd * hdr.emb_dim) else &.{},
        };
    }

    pub fn close(self: *Index) void {
        std.posix.munmap(self.data);
    }

    fn sliceAt(comptime T: type, data: []const u8, off: u64, n: usize) []const T {
        const p: [*]const T = @ptrCast(@alignCast(data.ptr + off));
        return p[0..n];
    }

    pub fn nDocs(self: *const Index) u32 {
        return self.hdr.n_docs;
    }

    pub fn term(self: *const Index, i: usize) []const u8 {
        return self.term_bytes[self.term_offsets[i]..self.term_offsets[i + 1]];
    }

    pub fn lookup(self: *const Index, t: []const u8) ?usize {
        var lo: usize = 0;
        var hi: usize = self.hdr.n_terms;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, self.term(mid), t)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return mid,
            }
        }
        return null;
    }

    pub fn doc(self: *const Index, id: u32) Doc {
        var pos: usize = self.doc_offsets[id];
        var fields: [5][]const u8 = undefined;
        for (&fields) |*f| {
            const len: usize = @intCast(varint.get(self.doc_store, &pos));
            f.* = self.doc_store[pos .. pos + len];
            pos += len;
        }
        return .{ .url = fields[0], .title = fields[1], .host = fields[2], .description = fields[3], .text = fields[4] };
    }

    pub fn embedding(self: *const Index, id: u32) ?[]const f16 {
        if (self.hdr.emb_dim == 0) return null;
        const d = self.hdr.emb_dim;
        const row = self.embeddings[@as(usize, id) * d ..][0..d];
        // All-zero rows mean the page had no embedding.
        for (row[0..8]) |x| if (x != 0) return row;
        return null;
    }
};

/// Stemmed, de-duplicated query terms. Caller frees with `freeTerms`.
pub fn queryTerms(gpa: Allocator, q: []const u8) ![][]u8 {
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |t| gpa.free(t);
        list.deinit(gpa);
    }
    var t = tokenizer.Tokenizer.init(q);
    outer: while (t.next()) |term| {
        for (list.items) |e| if (std.mem.eql(u8, e, term)) continue :outer;
        try list.append(gpa, try gpa.dupe(u8, term));
    }
    return list.toOwnedSlice(gpa);
}

pub fn freeTerms(gpa: Allocator, terms: [][]u8) void {
    for (terms) |t| gpa.free(t);
    gpa.free(terms);
}

fn hitLess(_: void, a: Hit, b: Hit) bool {
    return a.score > b.score or (a.score == b.score and a.doc < b.doc);
}

/// BM25F over the title-boosted term frequencies. Returns up to `n` hits sorted
/// by score; the caller owns the slice.
pub fn bm25(gpa: Allocator, idx: *const Index, terms: []const []const u8, n: usize, p: Params) ![]Hit {
    const nd = idx.nDocs();
    if (nd == 0 or terms.len == 0) return gpa.alloc(Hit, 0);
    const acc = try gpa.alloc(f32, nd);
    defer gpa.free(acc);
    @memset(acc, 0);
    var touched: std.ArrayList(u32) = .empty;
    defer touched.deinit(gpa);
    const n_f: f32 = @floatFromInt(nd);
    const tw = idx.hdr.title_weight;
    const avg = idx.hdr.avg_len;
    for (terms) |t| {
        const ti = idx.lookup(t) orelse continue;
        const df: f32 = @floatFromInt(idx.term_df[ti]);
        const idf = @log(1.0 + (n_f - df + 0.5) / (df + 0.5));
        var pos: usize = idx.post_offsets[ti];
        const end: usize = idx.post_offsets[ti + 1];
        var doc_id: u32 = 0;
        var first = true;
        while (pos < end) {
            const delta: u32 = @intCast(varint.get(idx.postings, &pos));
            doc_id = if (first) delta else doc_id + delta;
            first = false;
            const tf_b: f32 = @floatFromInt(varint.get(idx.postings, &pos));
            const tf_t: f32 = @floatFromInt(varint.get(idx.postings, &pos));
            const tf = tf_b + tw * tf_t;
            const norm = p.k1 * (1.0 - p.b + p.b * idx.doc_len[doc_id] / avg);
            if (acc[doc_id] == 0) try touched.append(gpa, doc_id);
            acc[doc_id] += idf * tf * (p.k1 + 1.0) / (tf + norm);
        }
    }
    // Keep the best n with a min-heap.
    var heap = std.PriorityQueue(Hit, void, struct {
        fn cmp(_: void, a: Hit, b: Hit) std.math.Order {
            return std.math.order(a.score, b.score);
        }
    }.cmp).init(gpa, {});
    defer heap.deinit();
    for (touched.items) |d| {
        var s = acc[d];
        if (p.prior_weight != 0) s *= 1.0 + p.prior_weight * idx.doc_prior[d];
        const h: Hit = .{ .doc = d, .score = s, .bm25 = s };
        if (heap.count() < n) {
            try heap.add(h);
        } else if (s > heap.peek().?.score) {
            _ = heap.remove();
            try heap.add(h);
        }
    }
    const out = try gpa.alloc(Hit, heap.count());
    var i: usize = 0;
    while (heap.removeOrNull()) |h| : (i += 1) out[i] = h;
    std.mem.sort(Hit, out, {}, hitLess);
    return out;
}

fn dotF16(a: []const f32, b: []const f16) f32 {
    var s: f32 = 0;
    const V = 8;
    var i: usize = 0;
    var acc: @Vector(V, f32) = @splat(0);
    while (i + V <= a.len) : (i += V) {
        const va: @Vector(V, f32) = a[i..][0..V].*;
        const vb16: @Vector(V, f16) = b[i..][0..V].*;
        acc += va * @as(@Vector(V, f32), @floatCast(vb16));
    }
    s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * @as(f32, @floatCast(b[i]));
    return s;
}

/// Rescores `hits` in place by fusing min-max-normalised BM25 with the cosine
/// similarity between the query embedding and each page's embedding.
pub fn rerank(idx: *const Index, hits: []Hit, qemb: []const f32, alpha: f32) void {
    if (hits.len == 0) return;
    var bmin: f32 = std.math.inf(f32);
    var bmax: f32 = -std.math.inf(f32);
    var cmin: f32 = std.math.inf(f32);
    var cmax: f32 = -std.math.inf(f32);
    for (hits) |*h| {
        h.cosine = if (idx.embedding(h.doc)) |e| dotF16(qemb, e) else 0;
        bmin = @min(bmin, h.bm25);
        bmax = @max(bmax, h.bm25);
        cmin = @min(cmin, h.cosine);
        cmax = @max(cmax, h.cosine);
    }
    const br = if (bmax > bmin) bmax - bmin else 1;
    const cr = if (cmax > cmin) cmax - cmin else 1;
    for (hits) |*h| {
        h.score = alpha * (h.bm25 - bmin) / br + (1 - alpha) * (h.cosine - cmin) / cr;
    }
    std.mem.sort(Hit, hits, {}, hitLess);
}

/// Keeps at most `max` hits per host, preserving order. Returns the new length.
pub fn diversify(idx: *const Index, hits: []Hit, max: u32, gpa: Allocator) !usize {
    if (max == 0) return hits.len;
    var counts: std.StringHashMapUnmanaged(u32) = .{};
    defer counts.deinit(gpa);
    var n: usize = 0;
    for (hits) |h| {
        const host = idx.doc(h.doc).host;
        const gop = try counts.getOrPut(gpa, host);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        if (gop.value_ptr.* >= max) continue;
        gop.value_ptr.* += 1;
        hits[n] = h;
        n += 1;
    }
    return n;
}

pub const Segment = struct { text: []const u8, hit: bool };

/// Picks the ~`width`-token window of `text` containing the most distinct
/// query terms and splits it into plain and highlighted segments.
pub fn snippet(arena: Allocator, text: []const u8, terms: []const []const u8, width: usize) ![]Segment {
    const Tok = struct { start: usize, end: usize, term_idx: i32 };
    var toks: std.ArrayList(Tok) = .empty;
    var t = tokenizer.Tokenizer.init(text);
    var limit: usize = 0;
    while (t.nextRaw()) |r| {
        limit += 1;
        if (limit > 3000) break;
        const start = r.start;
        const end = t.pos;
        var ti: i32 = -1;
        if (tokenizer.normalizeTerm(r.tok)) |nt| {
            for (terms, 0..) |q, i| if (std.mem.eql(u8, q, nt)) {
                ti = @intCast(i);
            };
        }
        try toks.append(arena, .{ .start = start, .end = end, .term_idx = ti });
    }
    if (toks.items.len == 0) return arena.alloc(Segment, 0);
    // Slide a window, maximising distinct terms then total hits.
    var best_start: usize = 0;
    var best_key: i64 = -1;
    var counts = try arena.alloc(u32, @max(terms.len, 1));
    @memset(counts, 0);
    var distinct: u32 = 0;
    var total: u32 = 0;
    var i: usize = 0;
    while (i < toks.items.len) : (i += 1) {
        const ti = toks.items[i].term_idx;
        if (ti >= 0) {
            if (counts[@intCast(ti)] == 0) distinct += 1;
            counts[@intCast(ti)] += 1;
            total += 1;
        }
        if (i >= width) {
            const old = toks.items[i - width].term_idx;
            if (old >= 0) {
                counts[@intCast(old)] -= 1;
                if (counts[@intCast(old)] == 0) distinct -= 1;
                total -= 1;
            }
        }
        const key: i64 = @as(i64, distinct) * 1000 + total;
        if (key > best_key) {
            best_key = key;
            best_start = if (i + 1 >= width) i + 1 - width else 0;
        }
    }
    // Start the window a few tokens before the first hit for context.
    const ws = best_start;
    const we = @min(toks.items.len, ws + width);
    var segs: std.ArrayList(Segment) = .empty;
    const byte_start = if (ws == 0) 0 else toks.items[ws].start;
    var cursor = byte_start;
    if (ws > 0) try segs.append(arena, .{ .text = "\u{2026} ", .hit = false });
    for (toks.items[ws..we]) |tk| {
        if (tk.term_idx < 0) continue;
        if (tk.start > cursor) try segs.append(arena, .{ .text = text[cursor..tk.start], .hit = false });
        try segs.append(arena, .{ .text = text[tk.start..tk.end], .hit = true });
        cursor = tk.end;
    }
    const byte_end = toks.items[we - 1].end;
    if (byte_end > cursor) try segs.append(arena, .{ .text = text[cursor..byte_end], .hit = false });
    if (we < toks.items.len) try segs.append(arena, .{ .text = " \u{2026}", .hit = false });
    return segs.toOwnedSlice(arena);
}

// ---------------------------------------------------------------- CLI

pub const Engine = struct {
    idx: Index,
    encoder: ?*@import("bert.zig").Encoder = null,

    /// Dense retrieval baseline: cosine similarity against every page
    /// embedding, no lexical matching at all.
    pub fn dense(e: *Engine, gpa: Allocator, q: []const u8, k: usize, p: Params) ![]Hit {
        const enc = e.encoder orelse return error.NoEncoder;
        const qemb = try enc.embed(gpa, q);
        defer gpa.free(qemb);
        return e.denseWith(gpa, qemb, k, p);
    }

    fn denseWith(e: *Engine, gpa: Allocator, qemb: []const f32, k: usize, p: Params) ![]Hit {
        var heap = std.PriorityQueue(Hit, void, struct {
            fn cmp(_: void, a: Hit, b: Hit) std.math.Order {
                return std.math.order(a.score, b.score);
            }
        }.cmp).init(gpa, {});
        defer heap.deinit();
        const want = k * 4;
        var d: u32 = 0;
        while (d < e.idx.nDocs()) : (d += 1) {
            const emb = e.idx.embedding(d) orelse continue;
            const c = dotF16(qemb, emb);
            const h: Hit = .{ .doc = d, .score = c, .bm25 = 0, .cosine = c };
            if (heap.count() < want) {
                try heap.add(h);
            } else if (c > heap.peek().?.score) {
                _ = heap.remove();
                try heap.add(h);
            }
        }
        const hits = try gpa.alloc(Hit, heap.count());
        var i: usize = 0;
        while (heap.removeOrNull()) |h| : (i += 1) hits[i] = h;
        std.mem.sort(Hit, hits, {}, hitLess);
        const n = try diversify(&e.idx, hits, p.max_per_host, gpa);
        return gpa.realloc(hits, @min(n, k));
    }

    /// Hybrid retrieval: the union of the BM25 top `rerank_depth` and the dense
    /// top `rerank_depth`, scored by the same min-max fusion as `rerank`.
    /// Reranking alone can only reorder what BM25 found; this also lets in
    /// pages that share no words with the query.
    pub fn hybrid(e: *Engine, gpa: Allocator, q: []const u8, k: usize, p: Params) ![]Hit {
        const enc = e.encoder orelse return error.NoEncoder;
        const terms = try queryTerms(gpa, q);
        defer freeTerms(gpa, terms);
        const lex = try bm25(gpa, &e.idx, terms, 1000, p);
        defer gpa.free(lex);
        var lex_score: std.AutoHashMapUnmanaged(u32, struct { s: f32, r: u32 }) = .{};
        defer lex_score.deinit(gpa);
        for (lex, 0..) |h, i| try lex_score.put(gpa, h.doc, .{ .s = h.bm25, .r = @intCast(i + 1) });
        const qemb = try enc.embed(gpa, q);
        defer gpa.free(qemb);
        var dp = p;
        dp.max_per_host = 0;
        const den = try e.denseWith(gpa, qemb, p.rerank_depth / 4 + 1, dp); // keeps up to 4x k before diversity
        defer gpa.free(den);
        var cand: std.ArrayList(Hit) = .empty;
        defer cand.deinit(gpa);
        var seen: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer seen.deinit(gpa);
        for (lex[0..@min(lex.len, p.rerank_depth)]) |h| {
            try seen.put(gpa, h.doc, {});
            var hh = h;
            hh.bm25_rank = lex_score.get(h.doc).?.r;
            try cand.append(gpa, hh);
        }
        for (den) |h| {
            if (seen.contains(h.doc)) continue;
            try seen.put(gpa, h.doc, {});
            const ls = lex_score.get(h.doc);
            try cand.append(gpa, .{ .doc = h.doc, .score = 0, .bm25 = if (ls) |x| x.s else 0, .bm25_rank = if (ls) |x| x.r else 0 });
        }
        rerank(&e.idx, cand.items, qemb, p.alpha);
        const n = try diversify(&e.idx, cand.items, p.max_per_host, gpa);
        return gpa.dupe(Hit, cand.items[0..@min(n, k)]);
    }

    /// Full pipeline: BM25 top `depth`, optional rerank, host diversity, top k.
    pub fn search(e: *Engine, gpa: Allocator, q: []const u8, k: usize, p: Params, use_rerank: bool) ![]Hit {
        const terms = try queryTerms(gpa, q);
        defer freeTerms(gpa, terms);
        const depth = @max(k * 4, p.rerank_depth);
        const hits = try bm25(gpa, &e.idx, terms, depth, p);
        for (hits, 0..) |*h, i| h.bm25_rank = @intCast(i + 1);
        if (use_rerank and e.encoder != null and e.idx.hdr.emb_dim > 0) {
            const n = @min(hits.len, p.rerank_depth);
            const qemb = try e.encoder.?.embed(gpa, q);
            defer gpa.free(qemb);
            rerank(&e.idx, hits[0..n], qemb, p.alpha);
        }
        const n = try diversify(&e.idx, hits, p.max_per_host, gpa);
        return gpa.realloc(hits, @min(n, k));
    }
};

const SearchOpts = struct {
    index: []const u8 = "",
    k: usize = 10,
    json: bool = false,
    rerank: bool = false,
    dense: bool = false,
    hybrid: bool = false,
    model: ?[]const u8 = null,
    params: Params = .{},
    queries: ?[]const u8 = null,
    run_out: ?[]const u8 = null,
    tag: []const u8 = "sws",
};

fn parseOpts(args: *main.Args, query: *std.ArrayList(u8), gpa: Allocator) !SearchOpts {
    var o: SearchOpts = .{};
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--index")) {
            o.index = args.value(a);
        } else if (std.mem.eql(u8, a, "--k")) {
            o.k = args.int(usize, a);
        } else if (std.mem.eql(u8, a, "--json")) {
            o.json = true;
        } else if (std.mem.eql(u8, a, "--rerank")) {
            o.rerank = true;
        } else if (std.mem.eql(u8, a, "--dense")) {
            o.dense = true;
        } else if (std.mem.eql(u8, a, "--hybrid")) {
            o.hybrid = true;
        } else if (std.mem.eql(u8, a, "--model")) {
            o.model = args.value(a);
        } else if (std.mem.eql(u8, a, "--alpha")) {
            o.params.alpha = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --alpha", .{});
        } else if (std.mem.eql(u8, a, "--prior")) {
            o.params.prior_weight = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --prior", .{});
        } else if (std.mem.eql(u8, a, "--per-host")) {
            o.params.max_per_host = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--depth")) {
            o.params.rerank_depth = args.int(u32, a);
        } else if (std.mem.eql(u8, a, "--k1")) {
            o.params.k1 = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --k1", .{});
        } else if (std.mem.eql(u8, a, "--b")) {
            o.params.b = std.fmt.parseFloat(f32, args.value(a)) catch main.fatal("bad --b", .{});
        } else if (std.mem.eql(u8, a, "--queries")) {
            o.queries = args.value(a);
        } else if (std.mem.eql(u8, a, "--run")) {
            o.run_out = args.value(a);
        } else if (std.mem.eql(u8, a, "--tag")) {
            o.tag = args.value(a);
        } else {
            if (query.items.len > 0) try query.append(gpa, ' ');
            try query.appendSlice(gpa, a);
        }
    }
    if (o.index.len == 0) main.fatal("--index is required", .{});
    return o;
}

fn openEngine(gpa: Allocator, o: SearchOpts) !Engine {
    var e: Engine = .{ .idx = try Index.open(o.index) };
    if (o.rerank or o.dense or o.hybrid) {
        const dir = o.model orelse main.fatal("--rerank and --dense need --model DIR", .{});
        e.encoder = try @import("bert.zig").Encoder.load(gpa, dir);
    }
    return e;
}

pub fn cmdSearch(gpa: Allocator, args: *main.Args) !void {
    var qbuf: std.ArrayList(u8) = .empty;
    defer qbuf.deinit(gpa);
    const o = try parseOpts(args, &qbuf, gpa);
    var engine = try openEngine(gpa, o);
    defer engine.idx.close();
    var out_buf: [64 * 1024]u8 = undefined;
    var stdout = std.fs.File.stdout().writer(&out_buf);
    const w = &stdout.interface;

    if (o.queries) |qpath| {
        // Batch mode: TSV "qid<TAB>query" in, TREC run format out.
        const data = try std.fs.cwd().readFileAlloc(gpa, qpath, 16 << 20);
        defer gpa.free(data);
        const out_file = if (o.run_out) |p| try std.fs.cwd().createFile(p, .{}) else null;
        defer if (out_file) |f| f.close();
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = if (out_file) |f| f.writer(&fbuf) else stdout;
        const rw = &fw.interface;
        var lines = std.mem.splitScalar(u8, data, '\n');
        var nq: usize = 0;
        var times: std.ArrayList(f64) = .empty;
        defer times.deinit(gpa);
        const t0 = std.time.nanoTimestamp();
        while (lines.next()) |line| {
            const l = std.mem.trim(u8, line, " \r");
            if (l.len == 0 or l[0] == '#') continue;
            const tab = std.mem.indexOfScalar(u8, l, '\t') orelse continue;
            const qid = l[0..tab];
            const tq = std.time.nanoTimestamp();
            const hits = if (o.hybrid) try engine.hybrid(gpa, l[tab + 1 ..], o.k, o.params) else if (o.dense) try engine.dense(gpa, l[tab + 1 ..], o.k, o.params) else try engine.search(gpa, l[tab + 1 ..], o.k, o.params, o.rerank);
            defer gpa.free(hits);
            try times.append(gpa, @as(f64, @floatFromInt(std.time.nanoTimestamp() - tq)) / 1e6);
            for (hits, 0..) |h, rank| {
                try rw.print("{s}\tQ0\t{s}\t{d}\t{d:.6}\t{s}\n", .{ qid, engine.idx.doc(h.doc).url, rank + 1, h.score, o.tag });
            }
            nq += 1;
        }
        try rw.flush();
        const ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e6;
        std.mem.sort(f64, times.items, {}, std.sort.asc(f64));
        const pct = struct {
            fn at(xs: []const f64, q: f64) f64 {
                if (xs.len == 0) return 0;
                return xs[@min(xs.len - 1, @as(usize, @intFromFloat(q * @as(f64, @floatFromInt(xs.len)))))];
            }
        };
        std.debug.print("{d} queries in {d:.1} ms ({d:.2} ms/query; p50 {d:.2} ms, p95 {d:.2} ms, max {d:.2} ms)\n", .{ nq, ms, ms / @as(f64, @floatFromInt(@max(nq, 1))), pct.at(times.items, 0.5), pct.at(times.items, 0.95), pct.at(times.items, 1.0) });
        return;
    }

    if (qbuf.items.len == 0) main.fatal("no query", .{});
    const t0 = std.time.nanoTimestamp();
    const hits = if (o.hybrid) try engine.hybrid(gpa, qbuf.items, o.k, o.params) else if (o.dense) try engine.dense(gpa, qbuf.items, o.k, o.params) else try engine.search(gpa, qbuf.items, o.k, o.params, o.rerank);
    defer gpa.free(hits);
    const us = @divTrunc(std.time.nanoTimestamp() - t0, 1000);
    const terms = try queryTerms(gpa, qbuf.items);
    defer freeTerms(gpa, terms);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    if (o.json) {
        try writeJson(arena.allocator(), w, &engine.idx, hits, terms, qbuf.items, us);
    } else {
        for (hits, 0..) |h, i| {
            const d = engine.idx.doc(h.doc);
            try w.print("{d:>2}. {s}\n    {s}\n    ", .{ i + 1, if (d.title.len > 0) d.title else d.url, d.url });
            const segs = try snippet(arena.allocator(), d.text, @ptrCast(terms), 30);
            for (segs) |s| {
                if (s.hit) try w.print("\x1b[1m{s}\x1b[0m", .{s.text}) else try w.writeAll(s.text);
            }
            try w.print("\n    bm25={d:.3} cos={d:.3} score={d:.3}\n", .{ h.bm25, h.cosine, h.score });
        }
        try w.print("{d} results in {d} µs\n", .{ hits.len, us });
    }
    try w.flush();
}

pub fn writeJson(arena: Allocator, w: *std.Io.Writer, idx: *const Index, hits: []const Hit, terms: []const []u8, q: []const u8, micros: i128) !void {
    var js: std.json.Stringify = .{ .writer = w };
    try js.beginObject();
    try js.objectField("query");
    try js.write(q);
    try js.objectField("micros");
    try js.write(@as(i64, @intCast(micros)));
    try js.objectField("n_docs");
    try js.write(idx.nDocs());
    try js.objectField("results");
    try js.beginArray();
    for (hits) |h| {
        const d = idx.doc(h.doc);
        try js.beginObject();
        try js.objectField("url");
        try js.write(d.url);
        try js.objectField("title");
        try js.write(d.title);
        try js.objectField("host");
        try js.write(d.host);
        try js.objectField("score");
        try js.write(h.score);
        try js.objectField("bm25");
        try js.write(h.bm25);
        try js.objectField("cosine");
        try js.write(h.cosine);
        try js.objectField("bm25_rank");
        try js.write(h.bm25_rank);
        try js.objectField("snippet");
        try js.beginArray();
        const segs = try snippet(arena, d.text, @ptrCast(terms), 32);
        for (segs) |s| {
            try js.beginArray();
            try js.write(s.text);
            try js.write(s.hit);
            try js.endArray();
        }
        try js.endArray();
        try js.endObject();
    }
    try js.endArray();
    try js.endObject();
    try w.writeByte('\n');
}

pub fn cmdStats(gpa: Allocator, args: *main.Args) !void {
    var qbuf: std.ArrayList(u8) = .empty;
    defer qbuf.deinit(gpa);
    const o = try parseOpts(args, &qbuf, gpa);
    var idx = try Index.open(o.index);
    defer idx.close();
    const h = idx.hdr;
    var hosts: std.StringHashMapUnmanaged(void) = .{};
    defer hosts.deinit(gpa);
    var i: u32 = 0;
    while (i < h.n_docs) : (i += 1) try hosts.put(gpa, idx.doc(i).host, {});
    std.debug.print(
        \\documents      {d}
        \\hosts          {d}
        \\terms          {d}
        \\postings       {d}
        \\avg doc length {d:.1} (title-weighted tokens)
        \\embeddings     {s}
        \\file size      {d:.1} MB (postings {d:.1} MB, doc store {d:.1} MB)
        \\
    , .{
        h.n_docs,                                                                  hosts.count(), h.n_terms, h.total_postings, h.avg_len,
        if (h.emb_dim > 0) "yes (384-d, f16)" else "no",
        @as(f64, @floatFromInt(h.file_size)) / 1e6,
        @as(f64, @floatFromInt(h.embeddings -| h.postings)) / 1e6,
        @as(f64, @floatFromInt(h.doc_len - h.doc_store)) / 1e6,
    });
}

test "snippet picks the window with the query terms" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const text = "Intro words that do not matter at all here. " ** 5 ++ "The crawler reads robots files before fetching pages politely. " ++ "Outro filler text goes on and on. " ** 5;
    var crawler_t = "crawler".*;
    var robot_t = "robot".*;
    const terms = [_][]const u8{ &crawler_t, &robot_t };
    const segs = try snippet(arena.allocator(), text, &terms, 12);
    var hits: usize = 0;
    for (segs) |s| if (s.hit) {
        hits += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), hits);
}
