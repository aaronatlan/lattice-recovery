"""Merges chunks produced by data_d.py (same configuration, consecutive seeds) into a single data set.

Usage: python3 merge_d.py --out data/d3_test data/d3_test_p0 data/d3_test_p1 ...
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("parts", nargs="+")
args = ap.parse_args()
recs, arrs = [], {}
for p in args.parts:
    recs += [json.loads(l) for l in open(p + "_maps.jsonl")]
    t = np.load(p + "_scal.npz")
    for k in ("sc", "y", "d", "mask", "meta"):
        arrs.setdefault(k, []).append(t[k])
    scal = t["scal"]
o = np.argsort([r["seed"] for r in recs], kind="stable")
cat = {k: np.concatenate(v)[o] for k, v in arrs.items()}
with open(args.out + "_maps.jsonl", "w") as fh:
    for i in o:
        fh.write(json.dumps(recs[i]) + "\n")
np.savez_compressed(args.out + "_scal.npz", scal=scal, **cat)
print(f"written {args.out}: {len(recs)} maps")
