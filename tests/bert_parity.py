"""Compare the Zig MiniLM encoder with sentence-transformers' own output.

reference.json comes from scripts/export_model.py (token ids and embeddings
produced by the Python library). Usage: python3 tests/bert_parity.py MODEL_DIR [sws]
"""
import json
import math
import subprocess
import sys

model = sys.argv[1]
sws = sys.argv[2] if len(sys.argv) > 2 else "zig-out/bin/sws"
ref = json.load(open(f"{model}/reference.json"))
worst = 1.0
for case in ref["cases"]:
    out = json.loads(subprocess.run([sws, "embed", "--model", model, case["text"]], capture_output=True, text=True, check=True).stdout)
    if out["ids"] != case["ids"]:
        print("token mismatch for", repr(case["text"][:60]))
        print("  zig:", out["ids"][:40])
        print("  ref:", case["ids"][:40])
        sys.exit(1)
    a, b = out["embedding"], case["embedding"]
    cos = sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    diff = max(abs(x - y) for x, y in zip(a, b))
    worst = min(worst, cos)
    print(f"{len(out['ids']):4d} tokens  cos={cos:.7f}  max|diff|={diff:.2e}  {out['micros']/1000:.1f} ms  {case['text'][:50]!r}")
    assert cos > 0.99999 and diff < 1e-4, "embedding mismatch"
print(f"parity ok: worst cosine {worst:.7f} over {len(ref['cases'])} cases")
