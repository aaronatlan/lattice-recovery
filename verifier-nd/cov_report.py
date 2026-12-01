"""Coverage table and learning-free rules for one or more data sets (data/<name>_maps.jsonl).

Usage: python3 cov_report.py data/d3_test data/d4_test ...
"""
import json, sys
import numpy as np

F_GRID = (0.6, 0.7, 0.8, 0.9, 1.0)
print("| set | " + " | ".join(f"cov. {f}" for f in F_GRID) + " | cov. all | original | geo-phase | max-lik. | "
      "candidates | s/map (candidates) |")
print("|---|" + "---|" * (len(F_GRID) + 6))
for p in sys.argv[1:]:
    R = [json.loads(l) for l in open(p + "_maps.jsonl")]
    cov = lambda g: np.mean([r["cover"] for r in g])
    ok = lambda m: np.mean([r[m]["d"] < 0.1 for r in R if m in r])
    print(f"| {p.split('/')[-1]} ({len(R)}) | " + " | ".join(f"{cov([r for r in R if r['f'] == f]):.0%}" for f in F_GRID)
          + f" | {cov(R):.1%} | {ok('base'):.1%} | {ok('geo-phase'):.1%} | {ok('max-ll'):.1%} | "
          f"{np.mean([r['ncand'] for r in R]):.0f} | {np.mean([r.get('t_cand', np.nan) for r in R]):.1f} |")
