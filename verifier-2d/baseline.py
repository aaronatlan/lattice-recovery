"""Original Fourier algorithm (rule "base" of rule_geo.py) on the same maps as gen_data.py.

Same cloud as gen_data.py (same parameters, same seed). Output: one line per map, {"seed", "f", "N", "d"} with d the
lattice distance d_F between the returned basis and the true one (right if d < 0.1).
Usage: python3 baseline.py --split test --n 6400 --workers 64 --out results/baseline/test.jsonl
"""
import argparse, json, os, sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_data import params, point_cloud, SEED0  # noqa: E402
from rule_geo import rules_on_cloud  # noqa: E402


def run_one(job):
    import warnings
    warnings.filterwarnings("ignore")
    seed, split = job
    B, a, R, Rc, f = params(seed, split)
    w = point_cloud(seed, B, R, a)
    d = rules_on_cloud(w, R, B, methods=("base",))["base"]["d"] if len(w) >= 3 else float("inf")
    return {"seed": seed, "f": round(f, 1), "N": len(w), "d": d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=tuple(SEED0), default="test")
    ap.add_argument("--n", type=int, default=6400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seeds = range(SEED0[args.split], SEED0[args.split] + args.n)
    with Pool(args.workers) as pool:
        res = list(pool.imap(run_one, [(s, args.split) for s in seeds], chunksize=4))
    with open(args.out, "w") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}: {len(res)} maps, original algorithm right on {sum(r['d'] < 0.1 for r in res) / len(res):.1%}")


if __name__ == "__main__":
    main()
