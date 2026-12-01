"""Training and test data for the neural verifier.

For each map: the candidate lattices proposed by Fourier (rule_rank.candidates, at most K1 × K2 = 72), and for
each candidate T:
- **the scalar features** of the learned ranking (rule_rank.FEATS), plus `reassigned`: the fraction of points that
  the one-point-per-site matching sends somewhere other than the nearest site, and `dummy`: the fraction sent to the
  dummy site. The matching is the robust version (rule_match.match_robust): the exact matching could take
  hours on some wrong lattices;
- **three 32 × 32 images in the coordinates of the candidate lattice**, u = T⁻¹ w:
  1. the residuals u mod 1, centered: if T is right, a Gaussian blob in the center (this is all the first-order
     information, phase included);
  2. the differences u_j − u_i between each point and its 12 nearest neighbours (in real space), on [−2, 2]²:
     if T is right, blobs at the integer points and a hole in the center, since two points do not share a site.
     This image does not depend on the origin;
  3. the residuals of the one-point-per-site matching, u_i − k_i, on [−0.8, 0.8]²: if T is right, a Gaussian.
  Each image is divided by its mean, then passed through log(1 + x).
If the candidate lattice is the right one, these images look the same for every lattice: the change of coordinates
does the equivariance work, and the network has a single question to learn ("is this Z² + noise, one point per site?").

Outputs: <out>.npz (with images, large) and <out>_scal.npz (features only, for the boosting baseline).
Arrays per map, padded to NC = 72 candidates with a mask.

Usage: python3 verif_data.py --split train --n 8000 --workers 32 --out data_verif/train
        python3 verif_data.py --split test --n 4000 --workers 32 --out data_verif/test
Seeds: test = 10^6 + i; train = 3·10^6 + i (as in rule_rank.py). Only R/R_c ≤ 1 is kept.
"""
import argparse, functools, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import lattice_distance, simulate  # noqa: E402
from nn_data2 import point_cloud, sample_params  # noqa: E402
from rule_match import match_robust, K1, K2, EPS  # noqa: E402
from rule_rank import candidates, fourier_features, add_relative, FEATS  # noqa: E402
from rule_geo import rules_on_cloud  # noqa: E402

NC = K1 * K2
IMG = 32
SCAL = FEATS + ("reassigned", "dummy")
KNN = 12


def match_full(w, T, R):
    """One-point-per-site matching, robust version (rule_match.match_robust: dummy site at cost 1, never stalls).
    Returns (total cost, k of each point's site, fraction of reassigned points, fraction sent to the dummy site)."""
    cost, kk, site, P, K, near = match_robust(w, T, R)
    return cost, kk, float(np.mean(site != near)), float(np.mean(site < 0))


def image(x, lo, hi):
    H = np.histogram2d(x[:, 0], x[:, 1], bins=IMG, range=[[lo, hi], [lo, hi]])[0]
    m = H.mean()
    return np.log1p(H / m) if m > 0 else H


def shifted_cloud(seed, B, R, a):
    """Cloud of a lattice shifted by an unknown vector c, uniform in the cell:
    W = {n + c + ξ_n} ∩ B_R. Simulated in B_{R+2}, shifted, then cut to B_R."""
    c = B @ np.random.default_rng([seed, zlib.crc32(b"nn2-shift") % 100000]).uniform(0, 1, 2)
    w = simulate(B, R + 2.0, a, np.random.default_rng([seed, zlib.crc32(b"nn2-cloud") % 100000])) + c
    return w[(w ** 2).sum(1) <= R * R]


def run_one(seed, cfg=None):
    """cfg (out-of-distribution tests): aeff = range of a·λ₂², shift = shifted lattice, recenter = candidates searched
    on |z|, then the shift is estimated and removed for each candidate, rules = Fourier rules computed on the same cloud."""
    import warnings
    warnings.filterwarnings("ignore")
    cfg = cfg or {}
    B, a, R, Rc, _ = sample_params(seed, test=True, covol=(1.0, 1.0), aeff=cfg.get("aeff"))
    f = round(R / Rc, 1)
    if f > 1.0:
        return None
    w = shifted_cloud(seed, B, R, a) if cfg.get("shift") else point_cloud(seed, B, R, a)
    N = len(w)
    nbr = cKDTree(w).query(w, k=KNN + 1)[1][:, 1:]
    dw = (w[nbr] - w[:, None, :]).reshape(-1, 2)                   # differences between neighbours, once per map
    rules = rules_on_cloud(w, R, B, methods=("base", "geo", "geo-phase")) if cfg.get("rules") else None
    recenter = cfg.get("recenter", False)
    rows, imgs, ds = [], [], []
    for c in candidates(w, R, use_phase=not recenter)[:NC]:
        T = c["T"]
        Ti = np.linalg.inv(T)
        wc = w
        if recenter:
            # shift estimated for this candidate: mean phase of each coordinate u_i = ⟨m_i, w⟩, then removed
            sh = np.angle(np.exp(2j * np.pi * (w @ Ti.T)).sum(0)) / (2 * np.pi)
            wc = w - T @ sh
        x = fourier_features(wc, R, c)
        cost, kk, reass, dummy = match_full(wc, T, R)
        x["cost"], x["reassigned"], x["dummy"] = cost / N, reass, dummy
        d = lattice_distance(T, B)["d_F"]
        x["y"] = d < EPS
        u = wc @ Ti.T
        im = [image((u + 0.5) % 1.0 - 0.5, -0.5, 0.5), image(dw @ Ti.T, -2.0, 2.0),
              image(u - kk, -0.8, 0.8) if kk is not None else np.zeros((IMG, IMG))]
        rows.append(x); imgs.append(np.stack(im)); ds.append(d)
    add_relative(rows)
    n = len(rows)
    img = np.zeros((NC, 3, IMG, IMG), np.float16)
    sc = np.zeros((NC, len(SCAL)), np.float32)
    y = np.zeros(NC, bool); mask = np.zeros(NC, bool); dd = np.full(NC, np.inf, np.float32)
    if n:
        img[:n] = np.stack(imgs)
        sc[:n] = np.nan_to_num(np.array([[r[k] for k in SCAL] for r in rows], np.float64), posinf=10.0, neginf=-50.0)
        y[:n] = [r["y"] for r in rows]; mask[:n] = True; dd[:n] = ds
    out = (img, sc, y, mask, dd, np.array([seed, f, N, R, a], np.float64))
    return out + ((rules,) if cfg.get("rules") else ())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--n", type=int, default=8000, help="number of seeds (about half fall below R_c)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="data_verif/train")
    ap.add_argument("--seed0", type=int, default=None, help="first seed (default 10^6 for test, 3·10^6 for training)")
    ap.add_argument("--aeff", type=float, nargs=2, default=None, help="range of a·λ₂² (default: the training range)")
    ap.add_argument("--shift", action="store_true", help="lattice shifted by an unknown translation")
    ap.add_argument("--recenter", action="store_true", help="candidates on |z|, shift estimated and removed per candidate")
    ap.add_argument("--rules", action="store_true", help="also compute the Fourier rules (base, geo, geo-phase) on each cloud")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seed0 = args.seed0 if args.seed0 is not None else (10 ** 6 if args.split == "test" else 3 * 10 ** 6)
    cfg = {"aeff": tuple(args.aeff) if args.aeff else None, "shift": args.shift, "recenter": args.recenter, "rules": args.rules}
    t0 = time.time()
    res = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(functools.partial(run_one, cfg=cfg), range(seed0, seed0 + args.n), chunksize=2)):
            if r is not None:
                res.append(r)
            if k % 500 == 0:
                print(f"  {k + 1}/{args.n}  ({time.time() - t0:.0f} s)", flush=True)
    img, sc, y, mask, d, meta = (np.stack(z) for z in list(zip(*res))[:6])
    np.savez(args.out + ".npz", img=img, sc=sc, y=y, mask=mask, d=d, meta=meta, scal=np.array(SCAL))
    np.savez(args.out + "_scal.npz", sc=sc, y=y, mask=mask, d=d, meta=meta, scal=np.array(SCAL))
    if args.rules:
        with open(args.out + "_rules.jsonl", "w") as fh:
            for r in res:
                fh.write(json.dumps({"seed": int(r[5][0]), "f": float(r[5][1]), **r[6]}) + "\n")
    print(f"written {args.out}.npz: {len(res)} maps, {int(mask.sum())} candidates, coverage "
          f"{np.mean((y & mask).any(1)):.1%}, in {time.time() - t0:.0f} s; options {cfg}")


if __name__ == "__main__":
    main()
