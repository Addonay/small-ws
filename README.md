# small·ws: a search engine for the small web

A search engine for personal websites and blogs, built from scratch. The
crawler, inverted index, BM25 ranker, HTTP server and even the sentence-
embedding model that reranks results are written in Zig, with no dependencies
beyond the standard library. Python is used only to measure ranking quality.

![demo](docs/demo.gif)

**Status:** {{STATUS}}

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
4. **Ranks** with BM25F (titles weighted 3x), keeps at most two results per
   site, and reranks the top 50 by fusing BM25 with the cosine similarity of
   the query and page embeddings. The query embedding is computed **in Zig**
   by a from-scratch implementation of all-MiniLM-L6-v2 (WordPiece tokenizer
   and transformer forward pass) that matches the Python library to 2e-7.
5. **Proves it.** 100 queries with written relevance descriptions, pooled
   blind judgments on a 0 to 2 scale, and P@10, nDCG@10 and MRR with bootstrap
   confidence intervals and paired significance tests.

## Results

{{RESULTS}}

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

{{LIMITS}}

## Credits

Seed list: [Kagi Small Web](https://github.com/kagisearch/smallweb) (MIT).
Embedding model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0).
Porter stemmer after Martin Porter's reference implementation.
