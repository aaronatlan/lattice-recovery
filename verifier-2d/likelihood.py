"""Likelihood features per candidate, added to the scalar features of the verifier (train.py --extra).

Model: each site n of the lattice gives exactly one point n + ξ (ξ ~ N(0, a/2 I)), and only the points that fall in
the window B_R are observed. The exact likelihood sums over all assignments points -> sites (a permanent). We keep
the best assignment instead:
    log p(W | T) ≈ max over injective σ of  Σ_i log φ(w_i − T k_σ(i)) + Σ_{free sites j} log P(T k_j + ξ ∉ B_R),
with φ the density of ξ. A free site in the middle of the window costs a lot (its point should be there), a free site
near the edge almost nothing. This one-point-per-site constraint is what carries the information when the noise is
strong: the mixture likelihood of latd.em_fit (each point drawn near any site) ignores it and often prefers a wrong
lattice to the true one.

For each candidate T, a is unknown: T and a are first refined by EM on the mixture model (latd.em_fit, started at
a = 0.2), then the assignment likelihood is computed with the estimated a. Nothing from the true model is used.
Four columns per candidate, in the order of the candidates of data/<name>.npz:
- `ll`: log-likelihood per point of the refined candidate;
- `lpost`: N (ll − best ll of the map), the log posterior relative to the best candidate (floored at −50);
- `a_em`: noise level estimated by EM (a wrong lattice explains the cloud with more noise);
- `move`: lattice distance between the candidate and its refined version.

Cost: about 3.5 s of CPU per map (EM and assignment on ~150 candidates), against a few ms for the network.

Usage, in chunks of maps, then assembly:
    python3 likelihood.py compute --data data/train.npz --split train --start 0 --n 8000 --workers 64 --out features/raw/train
    python3 likelihood.py build --data data/train.npz --raw features/raw/train --out features
"""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "verifier-nd"))
from gen_data import params, point_cloud  # noqa: E402
from lattice_fourier import _SL2Z  # noqa: E402
import latd  # noqa: E402

NAMES = ("ll", "lpost", "a_em", "move")
BIG = 1e6
DATA = {}


def ll_match(w, T, R, a):
    """Log-likelihood per point of the cloud w for the lattice T Z^2, best assignment (one point per site)."""
    n = len(w)
    s = np.sqrt(a / 2)
    P, _ = latd.lattice_points(T, R + 5 * s)
    if len(P) < n:
        return -np.inf
    r = np.linalg.norm(P, axis=1)
    lq = np.maximum(log_ndtr((r - R) / s), -50.0)            # log P(free site): its radial component leaves B_R
    D = ((w[:, None, :] - P[None]) ** 2).sum(-1) / a + np.log(np.pi * a)   # −log φ
    C = np.where(D < 40, D, BIG) + lq[None]                 # using site j costs −log φ and makes it not free
    i, j = linear_sum_assignment(C)
    if (C[i, j] >= BIG / 2).any():
        return -np.inf
    return float(-(C[i, j].sum() - lq.sum()) / n)


def dist_pairs(A, B, chunk=20000):
    """Lattice distance d_F(A_k, B_k) for each k (same formula as decision.dist_F, on pairs only)."""
    out = []
    for i in range(0, len(A), chunk):
        a, b = A[i:i + chunk], B[i:i + chunk]
        a = np.where((np.linalg.det(a) > 0)[:, None, None], a, a[:, :, ::-1])
        b = np.where((np.linalg.det(b) > 0)[:, None, None], b, b[:, :, ::-1])
        M = np.einsum("aij,gjk,akl->agil", a, _SL2Z, np.linalg.inv(b))
        out.append(np.sqrt(((M - np.eye(2)) ** 2).sum((-1, -2))).min(-1))
    return np.concatenate(out)


def init(path, split):
    d = np.load(path)
    DATA.update(off=d["off"], T=d["T"], meta=d["meta"], split=split)


def run_one(i):
    import warnings
    warnings.filterwarnings("ignore")
    off, T, meta = DATA["off"], DATA["T"], DATA["meta"]
    B, a, R, _, _ = params(int(meta[i, 0]), DATA["split"])
    w = point_cloud(int(meta[i, 0]), B, R, a)                # the observed cloud, regenerated from its seed
    out = {"ll": [], "a": [], "T": []}
    for t in T[int(off[i]):int(off[i + 1])]:
        tf, af, _ = latd.em_fit(w, t, R, 0.2, iters=12)
        out["T"].append(tf); out["a"].append(af); out["ll"].append(ll_match(w, tf, R, af))
    n = int(off[i + 1] - off[i])
    return {"ll": np.array(out["ll"]).reshape(n), "a": np.array(out["a"]).reshape(n),
            "T": np.array(out["T"]).reshape(n, 2, 2)}


def compute(args):
    M = len(np.load(args.data)["off"]) - 1
    idx = list(range(args.start, min(args.start + args.n, M)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, res = time.time(), []
    with Pool(args.workers, initializer=init, initargs=(args.data, args.split)) as pool:
        for k, r in enumerate(pool.imap(run_one, idx, chunksize=1)):
            res.append(r)
            if k % 400 == 0:
                print(f"  {k + 1}/{len(idx)}  ({time.time() - t0:.0f} s)", flush=True)
    np.savez(f"{args.out}_{args.start}.npz", maps=np.array(idx), **{k: np.concatenate([r[k] for r in res]) for k in res[0]})
    print(f"wrote {args.out}_{args.start}.npz: {len(idx)} maps in {time.time() - t0:.0f} s")


def build(args):
    d = np.load(args.data)
    off, meta, T = d["off"], d["meta"], d["T"]
    parts = sorted(glob.glob(args.raw + "_*.npz"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    P = [np.load(p) for p in parts]
    assert np.array_equal(np.concatenate([p["maps"] for p in P]), np.arange(len(off) - 1)), "missing maps"
    ll, a_em, T_em = (np.concatenate([p[k] for p in P]) for k in ("ll", "a", "T"))
    ll = np.maximum(np.nan_to_num(ll, nan=-10.0, neginf=-10.0, posinf=-10.0), -10.0)
    lpost = np.zeros_like(ll)
    for i in range(len(off) - 1):
        lo, hi = int(off[i]), int(off[i + 1])
        if hi > lo:
            lpost[lo:hi] = np.maximum(meta[i, 2] * (ll[lo:hi] - ll[lo:hi].max()), -50.0)
    move = dist_pairs(T, T_em)
    x = np.stack([ll, lpost, np.clip(a_em, 0, 2), np.minimum(move, 2.0)], 1).astype(np.float32)
    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.data))[0]
    np.savez(os.path.join(args.out, f"{name}.npz"), x=x, names=np.array(NAMES))
    print(f"wrote {args.out}/{name}.npz: {x.shape}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--data", required=True)
    c.add_argument("--split", required=True, help="train, val, calib or test (sets how the radius is drawn)")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    compute(args) if args.cmd == "compute" else build(args)


if __name__ == "__main__":
    main()
