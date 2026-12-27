# small·ws: a search engine for the small web

A search engine for personal websites and blogs, built from scratch. The
crawler, inverted index, BM25 ranker, HTTP server and even the sentence-
embedding model that reranks results are written in Zig, with no dependencies
beyond the standard library. Python is used only to measure ranking quality.

![demo](docs/demo.gif)

**Status:** working end to end on a crawl of 120,054 pages from 11,805 personal sites. Not hosted anywhere yet: run it locally with the steps below, or use the Dockerfile on any Linux machine with about 1 GB of RAM.

## What it does

1. **Crawls politely.** Starting from the 46,930 personal blogs in
   [Kagi Small Web](https://github.com/kagisearch/smallweb)'s human-reviewed
   list, the crawler reads each site's feed first (it lists the recent posts),
   then follows links within the site. It fetches `robots.txt` before anything
   else and obeys it, sends at most one request per site at a time, spaces
   them at least 2 seconds apart (longer if `Crawl-delay` asks), backs off on
   429 and 503, and names itself in the User-Agent with a link here.
2. **Filters out what is not the small web.** Pages are scored for ad-network
   and tracker scripts, affiliate links, keyword stuffing and link farms. Sites
   reached through links are dropped if their first page looks commercial, and
   a host whose pages are mostly flagged is dropped whole. Near-duplicates are
   removed with 64-bit SimHash.
3. **Indexes** titles, descriptions and text into one file: a sorted
   vocabulary, delta- and varint-compressed posting lists, a document store,
   a link-based prior and 384-dimensional page embeddings, all read with
   `mmap`.
4. **Ranks** two ways at once: BM25F over titles (weighted 3x) and text, and
   cosine similarity between the query's and every page's sentence embedding.
   The top 50 of each are fused, and at most two results per site are kept.
   The query embedding is computed **in Zig** by a from-scratch implementation
   of all-MiniLM-L6-v2 (WordPiece tokenizer and transformer forward pass) that
   matches the Python library to within 2e-7.
5. **Proves it.** 100 queries with written relevance descriptions, pooled
   blind judgments on a 0 to 2 scale, and P@10, nDCG@10 and MRR with bootstrap
   confidence intervals and paired significance tests.

## Results

**The crawl.** One GitHub Actions run fetched 120,054 pages from 11,805 sites
in 17 minutes (151,130 requests, 11.6 GB) with 128 threads, 2 seconds between
requests to the same site. robots.txt kept it away from 805 URLs. After
filtering (9,513 thin pages, 2,596 duplicate URLs, 1,990 near-duplicates,
1,093 noindex pages, 648 spam pages), the index holds **104,214 pages from
10,787 sites**: 1.08 million terms, 34.5 million postings, 661 MB on disk
including the page text for snippets and 384-d embeddings.

**Speed** on one 2.3 GHz Xeon core: BM25F answers in 0.6 ms at the median
(1.6 ms p95); hybrid search, including running the MiniLM encoder on the query,
in 15 ms (17 ms p95). Indexing takes 23 seconds.

**Quality** on 100 queries and 2,253 graded judgments
([details](eval/RESULTS.md)):

| system | P@10 | nDCG@10 | MRR@10 |
|---|---|---|---|
| BM25F | 0.694 | 0.589 | 0.838 |
| BM25F + link prior | 0.658 | 0.533 | 0.787 |
| Dense (MiniLM over all pages) | 0.769 | 0.688 | 0.937 |
| BM25F top 50 reranked by MiniLM | 0.772 | 0.670 | 0.926 |
| **Hybrid (both candidate lists fused)** | **0.824** | **0.733** | **0.945** |

Hybrid beats BM25F by 13 points of P@10 and 14 of nDCG@10, and dense retrieval
by 5 and 4.5 (all p < 0.001, paired randomisation test). The fusion weight was
chosen by two-fold cross-validation; the cross-validated scores (P@10 0.819,
nDCG@10 0.731) match the table. Two findings were not what I expected:
reranking the BM25 list is no better than dense retrieval alone, because it
cannot bring in pages BM25 never found; and the link prior hurts, because
personal sites rarely link to each other's posts, so it mostly promotes home
pages.

**Spam filtering** was audited by hand ([details](eval/SPAM_AUDIT.md)). On
sites found through links it is right about 7 times in 10; on the human-reviewed
seed sites it was wrong every time, so it is not applied there.

## Architecture

```
seeds (Kagi Small Web feeds)
   |
   v
sws crawl ---- robots.txt, per-host scheduler, feed-first, HTML scanner,
   |           spam signals, SimHash            -> pages.jsonl
   v
scripts/embed_docs.py (MiniLM, offline)         -> emb.f16
   |
   v
sws index ---- filters, dedup, link prior, BM25F postings -> index.sws (mmap)
   |
   v
sws serve ---- BM25F top 50 -> MiniLM query embedding (Zig) -> fused rerank
               -> 2 results per site -> JSON + static page
```

| file | what it is |
|---|---|
| `src/crawler.zig` | worker threads that each own a set of hosts, so per-host state needs no locks; inboxes route links between workers |
| `src/robots.zig` | RFC 9309 robots.txt: group selection, longest-match precedence, `*` and `$` patterns, Crawl-delay |
| `src/html.zig` | one-pass forgiving HTML scanner: title, meta, canonical, links, visible text without nav/header/footer, spam signals |
| `src/url.zig` | URL parsing, relative resolution, normalisation (dot segments, default ports, tracking parameters) |
| `src/tokenizer.zig`, `src/porter.zig` | tokenizer and the Porter stemmer (checked against the reference implementation's examples) |
| `src/simhash.zig` | 64-bit SimHash over word 3-shingles, banded lookup for near-duplicates |
| `src/spam.zig` | the spam score |
| `src/indexer.zig`, `src/index_format.zig` | index builder and the on-disk layout |
| `src/search.zig` | BM25F, embedding rerank, dense baseline, host diversity, snippets, batch runs |
| `src/bert.zig` | MiniLM encoder: safetensors loader, WordPiece, transformer, mean pooling |
| `src/server.zig` | HTTP API and static file server on `std.http.Server` |
| `eval/` | topics, judgments, pooling, metrics, cross-validation |

## Run it

Needs Zig 0.15.2 (`pip install ziglang==0.15.2` works too).

```sh
zig build -Doptimize=ReleaseFast
zig build test                      # unit tests
python3 tests/crawl_test.py         # crawler end to end against two local sites
python3 tests/search_test.py        # index, search and HTTP API

# crawl a sample of sites (be polite: keep the delay)
python3 scripts/sample_seeds.py 200 1 > seeds.txt
./zig-out/bin/sws crawl --seeds seeds.txt --blocklist seeds/blocklist.txt \
    --out pages.jsonl --per-host 10 --budget-s 600

./zig-out/bin/sws index --pages pages.jsonl --out index.sws
./zig-out/bin/sws search --index index.sws "writing a compiler"
./zig-out/bin/sws serve --index index.sws --web web --port 8080
```

For reranking, fetch the model (`scripts/fetch_model.sh`), embed the pages
(`scripts/embed_docs.py pages.jsonl --out emb`), build the index with
`--emb emb`, and pass `--model data/model` to `search --rerank` or `serve`.

The full crawl runs on GitHub Actions (`.github/workflows/crawl.yml`), started
by editing `crawl/request.json`. Because this repository is public and the
pages belong to their authors, the job encrypts the crawled text before
saving it (see `crawl/README.md`).

## Limits, honestly

- **Scale.** About 104,000 pages, not millions. The crawler was not the limit
  (it ran at 116 pages a second); the time to embed pages on CPU in CI (about
  95 minutes for this crawl) and the size of the data were.
- **One judge.** Every relevance judgment was made by Claude under written
  guidelines, blind to system and rank. Absolute scores depend on that judge;
  the comparisons between systems are the stronger result.
- **Recall is not measured.** Pools are the systems' top 10s.
- **Zig 0.15.2's std.http** panicked twice during early crawls (in its body
  drain and in gzip decoding). The crawler works around both: it asks for
  uncompressed responses and never lets the library drain a body. Requests
  can still block in a TLS handshake, since std.http has no connect timeout;
  20 of 128 threads were stuck that way at the end of the crawl, and the
  crawler shuts down without waiting for them.
- **English only, in practice**: the seed list is English and the tokenizer
  stems English. Other languages are indexed but not stemmed.
- **The spam filter** is hand-weighted heuristics, audited on 100 pages.

## Credits

Seed list: [Kagi Small Web](https://github.com/kagisearch/smallweb) (MIT).
Embedding model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0).
Porter stemmer after Martin Porter's reference implementation.
