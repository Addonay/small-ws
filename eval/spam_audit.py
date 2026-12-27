"""Sample pages the spam score flagged and pages it kept, for a hand check.

Usage: python3 eval/spam_audit.py pages.jsonl --n 40 --out eval/spam_sample.json
"""
import argparse
import json
import random

REASONS = ["ad_scripts", "affiliate", "link_farm", "keyword_stuffing", "spam_terms", "iframes", "thin", "trackers"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    flagged, kept = [], []
    for line in open(args.pages):
        p = json.loads(line)
        if p["words"] < 50 or p.get("noindex"):
            continue
        row = {"url": p["url"], "host": p["host"], "depth": p["depth"], "spam": p["spam"],
               "reasons": [r for i, r in enumerate(REASONS) if p["spam_reasons"] >> i & 1],
               "title": p["title"][:120], "text": p["text"][:600]}
        (flagged if p["spam"] >= (10**9 if p["depth"] == 0 else 4) else kept).append(row)
    rng = random.Random(5)
    # One page per host so a single big site cannot dominate the sample.
    def per_host(rows):
        seen, out = set(), []
        rng.shuffle(rows)
        for r in rows:
            if r["host"] not in seen:
                seen.add(r["host"])
                out.append(r)
        return out
    sample = {"flagged": per_host(flagged)[: args.n], "kept": per_host(kept)[: args.n],
              "counts": {"flagged": len(flagged), "kept": len(kept)}}
    json.dump(sample, open(args.out, "w"), indent=1)
    print(sample["counts"])


if __name__ == "__main__":
    main()
