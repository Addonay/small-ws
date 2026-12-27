#!/usr/bin/env bash
# Produce TREC runs for every system on the 100 evaluation queries.
# Usage: scripts/run_eval.sh INDEX MODEL_DIR [OUT_DIR]
set -euo pipefail
idx="$1"; model="$2"; out="${3:-eval/runs}"
sws=./zig-out/bin/sws
mkdir -p "$out"
q=eval/queries.tsv
$sws search --index "$idx" --queries $q --k 10 --tag bm25 --run "$out/bm25.trec"
$sws search --index "$idx" --queries $q --k 10 --tag bm25_prior --prior 0.3 --run "$out/bm25_prior.trec"
$sws search --index "$idx" --queries $q --k 10 --tag dense --dense --model "$model" --run "$out/dense.trec"
for a in 0.0 0.2 0.3 0.4 0.5 0.6 0.7 0.8; do
  $sws search --index "$idx" --queries $q --k 10 --tag "rerank_a$a" --rerank --alpha "$a" --model "$model" --run "$out/rerank_a$a.trec"
done
for a in 0.2 0.3 0.4 0.5 0.6; do
  $sws search --index "$idx" --queries $q --k 10 --tag "hybrid_a$a" --hybrid --alpha "$a" --model "$model" --run "$out/hybrid_a$a.trec"
done
ls "$out"
