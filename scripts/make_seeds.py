"""Build seeds/seeds.txt from Kagi's Small Web list (MIT licensed).

Kagi's list holds RSS/Atom feeds of personal blogs that humans reviewed:
no ads, no content farms, English, recently updated. We keep the feed URL
(the crawler reads it to find recent posts) and the site's home page.

Usage: python3 scripts/make_seeds.py path/to/kagisearch-smallweb/smallweb.txt [--sample N]
"""
import argparse
import random
import sys
from urllib.parse import urlsplit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("feeds")
    ap.add_argument("--sample", type=int, default=0, help="keep N random sites (0 = all)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="seeds/seeds.txt")
    args = ap.parse_args()

    by_host: dict[str, list[str]] = {}
    for line in open(args.feeds, encoding="utf-8", errors="replace"):
        url = line.strip()
        if not url or url.startswith("#"):
            continue
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            continue
        host = parts.hostname.lower()
        # YouTube channels and other platform feeds are not crawlable sites.
        if host.endswith(("youtube.com", "medium.com", "reddit.com")):
            continue
        by_host.setdefault(host, []).append(url)

    hosts = sorted(by_host)
    if args.sample:
        random.Random(args.seed).shuffle(hosts)
        hosts = sorted(hosts[: args.sample])

    with open(args.out, "w", encoding="utf-8") as out:
        out.write("# Seeds derived from Kagi Small Web (github.com/kagisearch/smallweb, MIT).\n")
        out.write("# One URL per line: each site's feed, then its home page.\n")
        for host in hosts:
            feed = by_host[host][0]
            scheme = urlsplit(feed).scheme
            out.write(f"{feed}\n{scheme}://{host}/\n")
    print(f"{len(hosts)} sites -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
