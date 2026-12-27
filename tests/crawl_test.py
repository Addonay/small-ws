"""End-to-end crawler test against two local sites.

Checks robots.txt, feed-first discovery, per-host routing, the new-host
depth limit, URL filters, 404 handling and the spam signal.
Usage: python3 tests/crawl_test.py [path/to/sws]
"""
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
SWS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "zig-out", "bin", "sws")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(root):
    handler = functools.partial(Quiet, directory=root)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    tmp = tempfile.mkdtemp()
    try:
        shutil.copytree(os.path.join(HERE, "fixtures"), os.path.join(tmp, "fx"))
        a = serve(os.path.join(tmp, "fx", "site_a"))
        b = serve(os.path.join(tmp, "fx", "site_b"))
        site_a = f"127.0.0.1:{a.server_address[1]}"
        site_b = f"localhost:{b.server_address[1]}"
        site_c = "127.0.0.3:9"  # beyond the depth limit; must never be requested
        for dirpath, _, files in os.walk(os.path.join(tmp, "fx")):
            for f in files:
                p = os.path.join(dirpath, f)
                s = open(p).read().replace("SITE_A", site_a).replace("SITE_B", site_b).replace("SITE_C", site_c)
                open(p, "w").write(s)
        seeds = os.path.join(tmp, "seeds.txt")
        open(seeds, "w").write(f"http://{site_a}/feed.xml\nhttp://{site_a}/\n")
        block = os.path.join(tmp, "block.txt")
        open(block, "w").write("*.twitter.com\n")
        out = os.path.join(tmp, "pages.jsonl")
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        r = subprocess.run(
            [SWS, "crawl", "--seeds", seeds, "--out", out, "--blocklist", block, "--workers", "4",
             "--delay-ms", "20", "--budget-s", "30", "--timeout-s", "5"],
            env=env, capture_output=True, text=True, timeout=90)
        print(r.stderr[:3000])
        assert r.returncode == 0, r.returncode
        pages = [json.loads(l) for l in open(out)]
        urls = {p["url"] for p in pages}
        want = {f"http://{site_a}/", f"http://{site_a}/about.html", f"http://{site_a}/posts/zig-allocators.html",
                f"http://{site_a}/posts/tomatoes.html", f"http://{site_a}/posts/feed-only.html",
                f"http://{site_b}/", f"http://{site_b}/keyboards.html"}
        missing = want - urls
        assert not missing, f"missing {missing}"
        extra = urls - want
        assert not extra, f"unexpected {extra}"
        by = {p["url"]: p for p in pages}
        assert by[f"http://{site_a}/posts/zig-allocators.html"]["title"] == "Allocators in Zig"
        assert "arena allocator" in by[f"http://{site_a}/posts/zig-allocators.html"]["text"]
        assert by[f"http://{site_b}/"]["spam"] >= 3, by[f"http://{site_b}/"]["spam"]
        assert by[f"http://{site_a}/"]["spam"] == 0
        assert by[f"http://{site_b}/"]["depth"] == 1
        # Resume: a first attempt stopped after 3 pages, a second attempt
        # skips those and must end with the same set and no repeats.
        first = os.path.join(tmp, "first.jsonl"); second = os.path.join(tmp, "second.jsonl")
        base = [SWS, "crawl", "--seeds", seeds, "--blocklist", block, "--workers", "4",
                "--delay-ms", "20", "--budget-s", "30", "--timeout-s", "5"]
        subprocess.run(base + ["--out", first, "--max-pages", "3"], env=env, capture_output=True, timeout=90, check=True)
        subprocess.run(base + ["--out", second, "--skip", first], env=env, capture_output=True, timeout=90, check=True)
        a1 = [json.loads(l)["url"] for l in open(first)]
        a2 = [json.loads(l)["url"] for l in open(second)]
        assert 3 <= len(a1) <= 4 + 3, a1
        assert not set(a1) & set(a2), set(a1) & set(a2)
        assert set(a1) | set(a2) == want, (set(a1) | set(a2)) ^ want
        print(f"crawl test passed: {len(pages)} pages; resume split {len(a1)}+{len(a2)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
