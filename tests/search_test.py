"""Index a small synthetic corpus and check search, filtering and the HTTP API.
Usage: python3 tests/search_test.py [path/to/sws]
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SWS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "zig-out", "bin", "sws")

FILLER = " ".join(f"word{i}" for i in range(60))


def page(url, title, text, **kw):
    host = url.split("/")[2]
    p = {"url": url, "host": host, "depth": 0, "title": title, "description": "", "lang": "en",
         "canonical": "", "noindex": False, "words": len(text.split()), "spam": 0, "spam_reasons": 0,
         "simhash": format(abs(hash(text)) & 0xFFFFFFFFFFFFFFFF, "016x"), "text": text, "outlinks": []}
    p.update(kw)
    return p


def main():
    tmp = tempfile.mkdtemp()
    pages = [
        page("https://ada.example/zig-allocators", "Allocators in Zig",
             "Zig passes allocators explicitly. An arena allocator frees everything at once. " + FILLER),
        page("https://ada.example/tomatoes", "Growing tomatoes on a balcony",
             "Cherry tomatoes grow well in pots on a sunny balcony. Water them deeply. " + FILLER,
             outlinks=["https://bo.example/keyboards"]),
        page("https://bo.example/keyboards", "My first 40% keyboard",
             "Mechanical keyboard switches, soldering and lubing stabilisers for a small keyboard. " + FILLER,
             outlinks=[]),
        page("https://bo.example/zig-mention", "Weekend notes",
             "I tried Zig this weekend and liked the allocator design, but mostly I built keyboards. " + FILLER),
        page("https://farm.example/a", "Best allocators 2024", "zig allocators zig allocators " + FILLER, spam=9, depth=1),
        page("https://ada.example/private", "Hidden", "zig allocators secret " + FILLER, noindex=True),
        page("https://ada.example/thin", "Thin", "zig allocators", words=2),
    ]
    # An exact duplicate under another URL and a near duplicate fingerprint.
    dup = dict(pages[0]); dup["url"] = "https://ada.example/zig-allocators?ref=x"; pages.append(dup)
    jsonl = os.path.join(tmp, "pages.jsonl")
    with open(jsonl, "w") as f:
        for p in pages:
            f.write(json.dumps(p) + "\n")
    idx = os.path.join(tmp, "test.sws")
    r = subprocess.run([SWS, "index", "--pages", jsonl, "--out", idx], capture_output=True, text=True)
    print(r.stderr)
    assert r.returncode == 0
    assert "kept 4" in r.stderr, r.stderr

    def search(q, *extra):
        out = subprocess.run([SWS, "search", "--index", idx, "--json", "--per-host", "0", *extra, q], capture_output=True, text=True, check=True).stdout
        return json.loads(out)

    res = search("zig allocators")
    urls = [h["url"] for h in res["results"]]
    assert urls[0] == "https://ada.example/zig-allocators", urls
    assert "https://ada.example/private" not in urls and "https://farm.example/a" not in urls
    assert any(seg[1] for seg in res["results"][0]["snippet"]), res["results"][0]["snippet"]
    assert search("growing tomato")["results"][0]["url"] == "https://ada.example/tomatoes"
    assert search("nothingmatchesthis")["results"] == []
    assert search("the and of")["results"] == []

    # Batch mode writes a TREC run.
    q = os.path.join(tmp, "q.tsv"); open(q, "w").write("1\tzig allocators\n2\tkeyboard switches\n")
    run = os.path.join(tmp, "run.trec")
    subprocess.run([SWS, "search", "--index", idx, "--queries", q, "--run", run, "--k", "5"], check=True, capture_output=True)
    lines = open(run).read().splitlines()
    assert lines[0].split("\t")[:4] == ["1", "Q0", "https://ada.example/zig-allocators", "1"], lines[0]

    # HTTP API.
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = subprocess.Popen([SWS, "serve", "--index", idx, "--port", str(port), "--web", os.path.join(HERE, "..", "web")], stderr=subprocess.PIPE)
    try:
        for _ in range(50):
            try:
                body = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/search?q=mechanical+keyboard&k=3").read()
                break
            except OSError:
                time.sleep(0.1)
        data = json.loads(body)
        assert data["results"][0]["url"] == "https://bo.example/keyboards", data
        assert data["n_docs"] == 4
    finally:
        srv.terminate()
    print("search test passed")


if __name__ == "__main__":
    main()
