"""Sanity checks for eval/evaluate.py on hand-computed values."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

qrels = {"1": {"a": 2, "b": 1, "c": 0, "z": 1}}
run = {"1": ["c", "a", "x", "b"]}
pq = ev.per_query(qrels, run)["1"]
assert abs(pq["p10"] - 0.2) < 1e-9
assert abs(pq["mrr10"] - 0.5) < 1e-9
dcg = 3 / math.log2(3) + 1 / math.log2(5)
idcg = 3 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
assert abs(pq["ndcg10"] - dcg / idcg) < 1e-9
assert abs(pq["judged10"] - 0.3) < 1e-9
assert ev.randomization_p([1, 1, 1, 1, 1, 1, 1, 1], [0] * 8) < 0.02
print("evaluate tests passed")
