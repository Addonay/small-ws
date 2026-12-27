"""Pick a reproducible random sample of seed sites from seeds/seeds.txt.

Usage: python3 scripts/sample_seeds.py N SEED > sample.txt
"""
import random
import sys
from urllib.parse import urlsplit

n, seed = int(sys.argv[1]), int(sys.argv[2])
by_host: dict[str, list[str]] = {}
for line in open("seeds/seeds.txt", encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    by_host.setdefault(urlsplit(line).hostname or "", []).append(line)
hosts = sorted(by_host)
random.Random(seed).shuffle(hosts)
for h in hosts[:n]:
    print("\n".join(by_host[h]))
