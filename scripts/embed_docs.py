"""Embed crawled pages with all-MiniLM-L6-v2 for reranking.

Writes into OUTDIR:
  emb_urls.txt   one URL per line
  emb.f16        float16 matrix, row i is the unit-length embedding of URL i

What is embedded: title, description and the start of the text, which is what
a reader sees first. The model truncates at 256 word pieces anyway.

Usage: python3 scripts/embed_docs.py pages.jsonl [more.jsonl] --out OUTDIR
"""
import argparse
import json
import os
import time


def doc_text(p: dict) -> str:
    parts = [p.get("title", ""), p.get("description", ""), p.get("text", "")]
    parts = [x if isinstance(x, str) else "" for x in parts]
    parts[2] = parts[2][:1500]
    return ". ".join(s.strip() for s in parts if s and s.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, device="cpu")
    urls, texts = [], []
    for path in args.pages:
        for line in open(path, encoding="utf-8"):
            p = json.loads(line)
            if p.get("words", 0) < 20:
                continue
            urls.append(p["url"])
            texts.append(doc_text(p))
    t0 = time.time()
    emb = model.encode(texts, batch_size=args.batch, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    print(f"embedded {len(texts)} pages in {time.time() - t0:.0f}s")
    os.makedirs(args.out, exist_ok=True)
    emb.astype("<f2").tofile(os.path.join(args.out, "emb.f16"))
    with open(os.path.join(args.out, "emb_urls.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(urls) + "\n")


if __name__ == "__main__":
    main()
