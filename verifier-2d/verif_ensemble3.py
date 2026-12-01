"""Ensemble of neural verifiers: average of the probabilities of several seeds.

The variance of an average of B correlated predictions is ρσ² + (1 − ρ)σ²/B: averaging helps as long as the models do
not all make the same mistakes. Thresholds are chosen on the validation set (same split for every seed).
Usage: python3 verif_ensemble3.py results/seed0 results/seed1 results/seed2 --out results/ensemble
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verif_train3 import report, load_refs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/ensemble")
    ap.add_argument("--ref", default="")
    ap.add_argument("--gbm", default="")
    ap.add_argument("--v1", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    P = [np.load(os.path.join(r, "probs.npz")) for r in args.runs]
    pv = np.mean([p["pv"] for p in P], 0); pt = np.mean([p["pt"] for p in P], 0)
    p0 = P[0]
    title = f"Ensemble of {len(P)} neural verifiers ({', '.join(os.path.basename(r) for r in args.runs)})"
    print(report(pv, p0["yv"], p0["mv"], pt, p0["yt"], p0["mt"], p0["meta_t"], args.out, title, load_refs(args)))


if __name__ == "__main__":
    main()
