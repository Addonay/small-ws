# Ranking quality

Collection: 104,214 pages from 10,787 personal sites (crawl run 6, December 27, 2026).
Queries: the 100 topics in `topics.jsonl`, written before any system was run.
Judgments: 2,253 in `qrels.tsv`, graded 0 to 2 under `JUDGING.md`, pooled from the
top 10 of every system below, so every system's top 10 is fully judged (judged@10 = 1.000).
Brackets are 95% bootstrap confidence intervals over queries.

| system | P@10 | nDCG@10 | MRR@10 |
|---|---|---|---|
| BM25F (titles x3) | 0.694 [0.646, 0.741] | 0.589 [0.546, 0.632] | 0.838 [0.781, 0.891] |
| BM25F + link prior | 0.658 [0.611, 0.704] | 0.533 [0.490, 0.578] | 0.787 [0.724, 0.843] |
| Dense: MiniLM cosine over all pages | 0.769 [0.724, 0.809] | 0.688 [0.647, 0.728] | 0.937 [0.894, 0.974] |
| BM25F top 50 reranked by MiniLM (alpha 0.5) | 0.772 [0.722, 0.818] | 0.670 [0.623, 0.713] | 0.926 [0.880, 0.963] |
| **Hybrid: BM25F top 50 + dense top 50, fused (alpha 0.3)** | **0.824 [0.783, 0.861]** | **0.733 [0.694, 0.770]** | **0.945 [0.910, 0.975]** |

Paired randomisation tests (10,000 permutations):
- Hybrid vs BM25F: P@10 +0.130, nDCG@10 +0.144, MRR +0.106, all p < 0.001; hybrid is better on 74 queries and worse on 23 by nDCG.
- Hybrid vs dense: P@10 +0.055 and nDCG@10 +0.045 (p < 0.001); MRR +0.007 (p = 0.57, no difference).
- Reranking the BM25 top 50 vs dense alone: no significant difference (nDCG -0.019, p = 0.30).
- The link prior hurts: nDCG -0.056 (p < 0.001). Few small-web pages link to each other, so the prior mostly rewards home pages. It is off by default.

Choosing alpha: alpha was picked by two-fold cross-validation (tune on odd query ids, score on even, and the reverse). The folds chose 0.2 and 0.3; the cross-validated hybrid scores P@10 0.819 and nDCG@10 0.731, within 0.005 of the alpha 0.3 row above, so the headline number is not an artefact of tuning on the test queries. `cv_hybrid.json` and `cv_rerank.json` hold the details.

What the numbers say
- Lexical matching alone misses relevant pages that use other words; the embedding finds them, and BM25 keeps the embedding honest on rare names and exact phrases (dense alone returns confident nonsense for "zig comptime", a topic with almost no pages in the crawl).
- Reranking cannot recover a page BM25 never retrieved. Taking the union of both candidate lists is what moves P@10 from 0.77 to 0.82.

Caveats
- One annotator: Claude judged every pair, blind to system and rank, reading title and the first 900 characters. No second judge measured agreement. Comparisons between systems share the judge and are more trustworthy than absolute values.
- The pool is the systems' own top 10s, so a relevant page that no system ranked in its top 10 is invisible; recall is not measured.
- Topics lean towards programming and hobbies, matching what the seed list's blogs write about.

Reproduce: `scripts/run_eval.sh INDEX MODEL_DIR`, then `python3 eval/evaluate.py eval/qrels.tsv eval/runs/*.trec`.
