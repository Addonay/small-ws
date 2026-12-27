//! On-disk layout of a search index. One file, little-endian, read with mmap.
//!
//!   Header                       (fixed, 256 bytes)
//!   doc_offsets  u64[n_docs+1]   into the doc store
//!   doc_store    per doc: varint-prefixed url, title, host, description, text
//!   doc_len      f32[n_docs]     weighted length used by BM25
//!   doc_prior    f32[n_docs]     static quality prior in [0, 1]
//!   term_offsets u32[n_terms+1]  into term_bytes
//!   term_bytes   sorted terms, concatenated
//!   term_df      u32[n_terms]
//!   post_offsets u64[n_terms+1]  into postings
//!   postings     per term: varint (doc_delta, tf_body, tf_title) triples
//!   embeddings   f16[n_docs * emb_dim] (optional; zero rows mean "none")
const std = @import("std");

pub const magic = "SWSIDX03";
pub const header_size = 256;

pub const Header = extern struct {
    magic: [8]u8,
    n_docs: u32,
    n_terms: u32,
    avg_len: f32,
    emb_dim: u32,
    title_weight: f32,
    _pad: u32 = 0,
    doc_offsets: u64,
    doc_store: u64,
    doc_len: u64,
    doc_prior: u64,
    term_offsets: u64,
    term_bytes: u64,
    term_df: u64,
    post_offsets: u64,
    postings: u64,
    embeddings: u64,
    total_postings: u64,
    file_size: u64,
};

comptime {
    std.debug.assert(@sizeOf(Header) <= header_size);
}
