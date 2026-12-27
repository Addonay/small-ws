"""Build judging pools: the union of each system's top K per query.

Writes one JSON file per batch of queries, each entry holding the query, its
description, and for every pooled page the URL, title and opening text, in a
shuffled order so the judge cannot tell which system found it or where it
ranked.

Usage: python3 eval/pool.py --topics eval/topics.jsonl --pages a.jsonl [b.jsonl]
           --runs runs/bm25.trec runs/rerank.trec --k 10 --out pools/ [--batch 10]
"""
import argparse
import json
import os
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", required=True)
    ap.add_argument("--pages", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--skip", help="existing qrels; already judged pairs are left out")
    args = ap.parse_args()

    topics = [json.loads(l) for l in open(args.topics)]
    pool = defaultdict(set)
    for path in args.runs:
        for line in open(path):
            qid, _, url, rank = line.split("\t")[:4]
            if int(rank) <= args.k:
                pool[qid].add(url)
    done = set()
    if args.skip and os.path.exists(args.skip):
        for line in open(args.skip):
            p = line.split()
            done.add((p[0], p[2]))
    need = {u for urls in pool.values() for u in urls}
    info = {}
    for path in args.pages:
        for line in open(path):
            p = json.loads(line)
            for key in (p.get("final_url"), p["url"]):
                if key in need and key not in info:
                    info[key] = {"title": p.get("title", ""), "text": (p.get("description", "") + " " + p.get("text", ""))[:900]}
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(3)
    batch, n_batch, total = [], 0, 0
    for t in topics:
        urls = sorted(u for u in pool.get(t["qid"], ()) if (t["qid"], u) not in done)
        rng.shuffle(urls)
        docs = [{"url": u, **info.get(u, {"title": "", "text": ""})} for u in urls]
        total += len(docs)
        batch.append({"qid": t["qid"], "query": t["query"], "description": t["description"], "docs": docs})
        if len(batch) == args.batch:
            json.dump(batch, open(os.path.join(args.out, f"pool_{n_batch:02d}.json"), "w"), indent=1)
            batch, n_batch = [], n_batch + 1
    if batch:
        json.dump(batch, open(os.path.join(args.out, f"pool_{n_batch:02d}.json"), "w"), indent=1)
        n_batch += 1
    print(f"{total} query-page pairs to judge in {n_batch} files")


if __name__ == "__main__":
    main()
