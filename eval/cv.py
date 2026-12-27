"""Two-fold cross-validation of the rerank weight alpha.

alpha is chosen on odd-numbered queries and scored on even ones, then the other
way round, so the reported number never comes from queries used to pick it.

Usage: python3 eval/cv.py eval/qrels.tsv eval/runs [--metric ndcg10]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qrels")
    ap.add_argument("runs_dir")
    ap.add_argument("--metric", default="ndcg10")
    ap.add_argument("--prefix", default="rerank_a", help="run files named PREFIX<alpha>.trec")
    ap.add_argument("--json")
    args = ap.parse_args()
    qrels = ev.read_qrels(args.qrels)
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.runs_dir, args.prefix + "*.trec"))):
        alpha = float(os.path.basename(path)[len(args.prefix):-len(".trec")])
        runs[alpha] = ev.per_query(qrels, ev.read_run(path))
    qids = sorted(qrels, key=int)
    folds = [[q for q in qids if int(q) % 2 == 1], [q for q in qids if int(q) % 2 == 0]]
    chosen, test_scores = [], {}
    for train, test in (folds, folds[::-1]):
        best = max(runs, key=lambda a: ev.mean([runs[a][q][args.metric] for q in train]))
        chosen.append(best)
        for q in test:
            test_scores[q] = {m: runs[best][q][m] for m in ("p10", "ndcg10", "mrr10", "judged10")}
    print("alpha by fold:", chosen)
    for a in sorted(runs):
        print(f"  alpha={a:.1f}  {args.metric}={ev.mean([runs[a][q][args.metric] for q in qids]):.3f}")
    summary = {}
    for m in ("p10", "ndcg10", "mrr10", "judged10"):
        xs = [test_scores[q][m] for q in qids]
        lo, hi = ev.bootstrap_ci(xs)
        summary[m] = {"mean": ev.mean(xs), "ci95": [lo, hi]}
        print(f"cross-validated {m}: {ev.mean(xs):.3f} [{lo:.3f}, {hi:.3f}]")
    # Also write the cross-validated run's per-query values as a pseudo-run for evaluate.py comparisons.
    if args.json:
        json.dump({"alphas": chosen, "summary": summary, "per_query": test_scores}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
