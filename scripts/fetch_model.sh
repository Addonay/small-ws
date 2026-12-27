#!/usr/bin/env bash
# Fetch the exported all-MiniLM-L6-v2 files into data/model/ (public model, Apache-2.0).
set -euo pipefail
git fetch -q origin "refs/heads/model-minilm:refs/remotes/origin/model-minilm"
mkdir -p data/model
git archive origin/model-minilm | tar -x -C data/model
cat data/model/model.safetensors.part-* > data/model/model.safetensors
rm data/model/model.safetensors.part-*
echo "model in data/model"
