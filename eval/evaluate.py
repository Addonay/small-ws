"""Score TREC-format runs against graded judgments.

Metrics (cut-off 10): P@10 (relevance >= 1 counts), nDCG@10 (gain 2^rel - 1,
ideal ranking from all judged documents of the query), MRR@10, and judged@10,
the share of the top 10 that has a judgment. Unjudged documents count as not
relevant, as is standard; judged@10 shows how much that matters.

95% confidence intervals come from a bootstrap over queries. Differences
between two systems are tested with a paired randomisation test.

Usage:
  python3 eval/evaluate.py eval/qrels.tsv runs/bm25.trec runs/rerank.trec [--json out.json]
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict

K = 10


def read_qrels(path):
    q = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) < 4 or line.startswith("#"):
            continue
        qid, _, doc, rel = parts[0], parts[1], parts[2], int(parts[3])
        q[qid][doc] = rel
    return q


def read_run(path):
    r = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4:
            parts = line.split()
        qid, doc, rank = parts[0], parts[2], int(parts[3])
        r[qid].append((rank, doc))
    return {q: [d for _, d in sorted(v)] for q, v in r.items()}


def per_query(qrels, run):
    out = {}
    for qid, judged in qrels.items():
        docs = run.get(qid, [])[:K]
        rels = [judged.get(d, 0) for d in docs]
        p = sum(1 for x in rels if x >= 1) / K
        dcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(rels))
        ideal = sorted(judged.values(), reverse=True)[:K]
        idcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(ideal))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        rr = next((1 / (i + 1) for i, x in enumerate(rels) if x >= 1), 0.0)
        cov = sum(1 for d in docs if d in judged) / K
        out[qid] = {"p10": p, "ndcg10": ndcg, "mrr10": rr, "judged10": cov}
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(xs, n=2000, seed=1):
    rng = random.Random(seed)
    means = sorted(mean([rng.choice(xs) for _ in xs]) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def randomization_p(a, b, n=10000, seed=2):
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(mean(diffs))
    hits = 0
    for _ in range(n):
        s = mean([d if rng.random() < 0.5 else -d for d in diffs])
        if abs(s) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qrels")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    args = ap.parse_args()
    qrels = read_qrels(args.qrels)
    qids = sorted(qrels)
    results = {}
    print(f"{len(qids)} judged queries, {sum(len(v) for v in qrels.values())} judgments\n")
    print(f"| system | P@10 | nDCG@10 | MRR@10 | judged@10 |")
    print(f"|---|---|---|---|---|")
    for path in args.runs:
        name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        pq = per_query(qrels, read_run(path))
        row = {}
        cells = []
        for m in ("p10", "ndcg10", "mrr10", "judged10"):
            xs = [pq[q][m] for q in qids]
            lo, hi = bootstrap_ci(xs)
            row[m] = {"mean": mean(xs), "ci95": [lo, hi], "per_query": {q: pq[q][m] for q in qids}}
            cells.append(f"{mean(xs):.3f} [{lo:.3f}, {hi:.3f}]")
        results[name] = row
        print(f"| {name} | " + " | ".join(cells) + " |")
    names = list(results)
    if len(names) >= 2:
        print()
        base = names[0]
        for other in names[1:]:
            for m in ("p10", "ndcg10", "mrr10"):
                a = [results[other][m]["per_query"][q] for q in qids]
                b = [results[base][m]["per_query"][q] for q in qids]
                d = mean(a) - mean(b)
                p = randomization_p(a, b)
                wins = sum(1 for x, y in zip(a, b) if x > y)
                losses = sum(1 for x, y in zip(a, b) if x < y)
                print(f"{other} vs {base} on {m}: {d:+.3f} (p = {p:.4f}; better on {wins} queries, worse on {losses})")
                results[other].setdefault("vs_" + base, {})[m] = {"diff": d, "p": p, "wins": wins, "losses": losses}
    if args.json:
        json.dump({"n_queries": len(qids), "systems": results}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
