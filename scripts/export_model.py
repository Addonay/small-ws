"""Export all-MiniLM-L6-v2 (Apache-2.0) for the Zig query encoder, plus
reference embeddings that the parity test compares against.

Usage: python3 scripts/export_model.py OUTDIR
"""
import json
import os
import shutil
import sys

from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

NAME = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCES = [
    "how to write a search engine",
    "Growing tomatoes on a balcony in pots",
    "Zig allocators: arena vs general purpose",
    "mechanical keyboard switches, lubing stabilisers!",
    "Émile's café — naïve résumé (déjà vu)",
    "self-hosting email in 2024 is still painful",
    "a",
    "The quick brown fox jumps over the lazy dog. " * 40,
]


def main() -> None:
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    path = snapshot_download(NAME, allow_patterns=["model.safetensors", "vocab.txt", "config.json", "tokenizer_config.json", "README.md"])
    for f in os.listdir(path):
        src = os.path.join(path, f)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(out, f))
    model = SentenceTransformer(NAME, device="cpu")
    emb = model.encode(SENTENCES, normalize_embeddings=True)
    tok = model.tokenizer
    ref = [{"text": s, "ids": tok(s, truncation=True, max_length=model.max_seq_length)["input_ids"], "embedding": [float(x) for x in e]} for s, e in zip(SENTENCES, emb)]
    json.dump({"model": NAME, "max_seq_length": model.max_seq_length, "cases": ref}, open(os.path.join(out, "reference.json"), "w"))
    print("exported", NAME)


if __name__ == "__main__":
    main()
