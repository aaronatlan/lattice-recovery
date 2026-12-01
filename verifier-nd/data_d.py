"""Data sets in dimension d: reference rules, Fourier candidates and their features, labels.

For each seed: a covolume-1 lattice (latd.random_lattice), noise with a·λ_d² uniform on [0.15, 0.28] (λ_d =
d-th minimum of the dual, like a·λ₂² in 2D), R = f R_c with f = 0.6, 0.7, 0.8, 0.9, 1.0 depending on the seed (as in the
test 2D). Sorties :
  <out>_maps.jsonl: per map, the base and geo-phase rules ({Z, d}), the number of candidates, the coverage;
  <out>_scal.npz  : features per candidate (propose.FEATS), labels y (d < 0.1), distances, mask, metadata.

Usage: python3 data_d.py --d 3 --n 1000 --seed0 1000000 --out data/d3_test --workers 16
"""
import argparse, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import latd  # noqa: E402
import propose  # noqa: E402

F_GRID = (0.6, 0.7, 0.8, 0.9, 1.0)
EPS = 0.1


def sample(seed, d, aeff=(0.15, 0.28), grid="f"):
    """grid = "f": R/R_c = f ∈ F_GRID (as in 2D). grid = "rho": signal-to-floor ratio ρ = f^{d/2} ∈ F_GRID, i.e.
    R/R_c = ρ^{2/d} (in d = 2 this is the same grid; in d = 4, R/R_c from 0.77 to 1): at equal ρ, dimensions
    are compared at equal difficulty for the Fourier map."""
    rng = np.random.default_rng([seed, d, zlib.crc32(b"dimd-params") % 100000])
    B = latd.random_lattice(rng, d)
    lam_d = latd.successive_minima(latd.dual_basis(B))[-1]
    a = float(rng.uniform(*aeff) / lam_d ** 2)
    Rc = latd.R_crit(B, a)
    f = F_GRID[seed % len(F_GRID)]
    ratio = f ** (2.0 / d) if grid == "rho" else f
    return B, a, ratio * Rc, Rc, f


def run_one(job):
    import warnings
    warnings.filterwarnings("ignore")
    seed, d, aeff, use_phase, K, refine, extra, red, grid, beam = job
    propose.RED = red
    FE = propose.FEATS2 if extra else propose.FEATS
    B, a, R, Rc, f = sample(seed, d, aeff, grid)
    w = latd.simulate(B, R, a, np.random.default_rng([seed, d, zlib.crc32(b"dimd-cloud") % 100000]))
    F = propose.Field(w, R, d, use_phase=use_phase)
    Tb, Zb = propose.base_rule(F)
    t0 = time.time()
    cands = propose.candidates_beam(F, K, n_em=beam) if beam else propose.candidates(F, K=K, refine=refine)
    rows = propose.features(F, cands, extra=extra)
    ds = np.array([latd.lattice_distance(c["T"], B) for c in cands])
    ig = int(np.argmax([c["geo"] for c in cands])) if cands else -1
    rec = {"seed": seed, "d": d, "f": f, "grid": grid, "RRc": R / Rc, "N": len(w), "R": R, "a": a,
           "base": {"Z": Zb, "d": latd.lattice_distance(Tb, B) if Tb is not None else float("inf")},
           "geo-phase": {"Z": cands[ig]["geo"] if cands else -50.0, "d": float(ds[ig]) if cands else float("inf")},
           "ncand": len(cands), "cover": bool((ds < EPS).any()), "t_cand": time.time() - t0}
    if cands and np.isfinite([c["ll"] for c in cands]).any():   # learning-free rule: maximum likelihood
        il = int(np.nanargmax([c["ll"] for c in cands]))
        rec["max-ll"] = {"Z": float(cands[il]["ll"]), "d": float(ds[il])}
    else:
        rec["max-ll"] = {"Z": -np.inf, "d": float("inf")}
    X = np.array([[r[k] for k in FE] for r in rows], np.float32) if rows else np.zeros((0, len(FE)), np.float32)
    return rec, X, ds.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=10 ** 6)
    ap.add_argument("--aeff", type=float, nargs=2, default=(0.15, 0.28))
    ap.add_argument("--no-phase", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--K", type=int, nargs="+", default=None, help="tree width per step (default propose.K_TREE)")
    ap.add_argument("--refine", default="em", choices=("em", "icp", "none"))
    ap.add_argument("--extra", action="store_true", help="extra features: site occupancy, global Fourier score")
    ap.add_argument("--red", type=float, default=0.5, help="size reduction in the tree (0.5 = reduced basis; 1 = relaxed)")
    ap.add_argument("--grid", default="f", choices=("f", "rho"), help="f: R/R_c ∈ F_GRID; rho: ρ = (R/R_c)^{d/2} ∈ F_GRID")
    ap.add_argument("--beam", type=int, default=0, help="beam search: EM on the N best leaves (0 = off)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    K = tuple(args.K) if args.K else propose.K_TREE[args.d]
    jobs = [(args.seed0 + i, args.d, tuple(args.aeff), not args.no_phase, K, args.refine, args.extra, args.red, args.grid,
             args.beam) for i in range(args.n)]
    FE = propose.FEATS2 if args.extra else propose.FEATS
    NC = min(int(np.prod(K)), args.beam) if args.beam else int(np.prod(K))
    recs, SC, Y, DD, MK, META = [], [], [], [], [], []
    t0 = time.time()
    with Pool(args.workers) as pool, open(args.out + "_maps.jsonl", "w") as fh:
        for k, (rec, X, ds) in enumerate(pool.imap(run_one, jobs, chunksize=2)):
            fh.write(json.dumps(rec) + "\n")
            n = len(ds)
            sc = np.zeros((NC, len(FE)), np.float32); sc[:n] = np.nan_to_num(X, posinf=10, neginf=-50)
            dd = np.full(NC, np.inf, np.float32); dd[:n] = ds
            mk = np.zeros(NC, bool); mk[:n] = True
            SC.append(sc); DD.append(dd); MK.append(mk); Y.append(dd < EPS)
            META.append([rec["seed"], rec["f"], rec["N"], rec["R"], rec["a"]])
            if k % 200 == 0:
                print(f"  {k + 1}/{args.n} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(args.out + "_scal.npz", sc=np.stack(SC), y=np.stack(Y), d=np.stack(DD), mask=np.stack(MK),
                        meta=np.array(META), scal=np.array(FE))
    print(f"written {args.out}_scal.npz and _maps.jsonl: {args.n} maps in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
