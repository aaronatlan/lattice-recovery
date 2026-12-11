"""Data of the neural verifier, for R/R_c from 0.3 to 1.

For each map: the candidate lattices proposed by Fourier, and for each candidate T the scalar features and three
32 x 32 histograms in candidate coordinates u = T^-1 w (built as in verif_data.py: match_full, image). Compared with
the fixed-size format of verif_data.py:
1. **R/R_c from 0.3 to 1.** Training: f uniform on [0.3, 1]. Validation, calibration and test: f on the grid
   0.3, 0.4, ..., 1.0, so that results can be reported per value of f.
2. **Search tree 20 x 10** over the Fourier peaks (instead of 12 x 6): about 5 more points of coverage at 0.4 and
   0.5 R_c.
3. **Duplicates merged at generation.** Two candidates within d_F < DEDUP_TOL = 0.02 are the same lattice (nearby
   peaks of one maximum, refined to almost the same point). The first one (highest peaks) is kept, and the number of
   copies becomes a feature (`copies`). A tolerance of 0.1 (the label tolerance) would remove more candidates but can
   lose the true lattice, since the kept representative may be just over 0.1 away from it. Candidates that are still
   close (0.02 to 0.1) are grouped at decision time (decision.py), using the bases stored here (`T`).
4. **Candidates refined by hard EM** (refine.py). Each candidate is refined (one point per site, then T and a by least
   squares), then duplicates are merged again, since several candidates converge to the same lattice; `copies` becomes
   the sum of the merged copies. All features are computed on the refined lattice, plus four likelihood features:
   `ll` (log-likelihood per point, best assignment, estimated a), `lpost` = N (ll − best ll of the map), floored at
   −50, `a_em` (estimated a) and `move` (d_F between the raw and the refined candidate). The label is
   d_F(refined T, L) < 0.1.

Ragged format (no padding to a fixed number of candidates): img [C, 3, 32, 32] float16, sc [C, S], y [C], d [C],
T [C, 2, 2], and off [M + 1]: the candidates of map i are off[i]:off[i + 1]. meta [M, 5] = (seed, f, N, R, a).

Seeds: train 8,000,000 + i, validation 8,100,000 + i, calibration 8,200,000 + i, test 8,300,000 + i.
Cost: 1 to 10 s of CPU per map (about 150 candidates, more for large maps), mostly the refinement.
Usage: python3 gen_data.py --split test --n 6400 --workers 64 --out data/test
       (--start S for a chunk: seeds SEED0 + S to SEED0 + S + n − 1, written to <out>_<S>.npz; --merge to join them)
"""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import M_grid, refine_peak, gauss_reduce, dual_basis, lattice_distance  # noqa: E402
from nn_data2 import point_cloud, sample_params, LAM  # noqa: E402
from run_mc import LAM_MIN  # noqa: E402
from rule_match import local_max, EPS  # noqa: E402
from rule_rank import fourier_features, add_relative  # noqa: E402
from verif_data import match_full, image, KNN, SCAL as SCAL_BASE  # noqa: E402
from decision import dist_F  # noqa: E402
from refine import refine, LLF  # noqa: E402

SCAL = SCAL_BASE + ("copies",) + LLF
FS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
F_RANGE = (0.3, 1.0)
SEED0 = {"train": 8_000_000, "val": 8_100_000, "calib": 8_200_000, "test": 8_300_000}
TREE = (20, 10)
DEDUP_TOL = 0.02


def params(seed, split):
    """Lattice, noise and R_c as in the rest of the 2D code; only f = R/R_c changes."""
    B, a, _, Rc, _ = sample_params(seed, test=True, covol=(1.0, 1.0))
    if split == "train":
        f = float(np.random.default_rng([seed, 4242]).uniform(*F_RANGE))
    else:
        f = FS[seed % len(FS)]
    return B, a, f * Rc, Rc, f


def candidates(w, R, K1, K2):
    """rule_rank.candidates with K1 and K2 as parameters (refined peaks are cached)."""
    N = len(w)
    G = M_grid(w, R, Lam=LAM, keep_complex=True)
    zre = np.real(G.C) * np.pi * R * R / np.sqrt(N)
    lx, ly = G.lx, G.ly
    r = np.hypot(lx, ly)
    cell = G.step ** 2
    D, tol = N / (np.pi * R * R), 1.0 / R
    ann = (r >= LAM_MIN) & (r <= LAM)
    half = (lx > 0) | ((lx == 0) & (ly > 0))
    m1 = ann & half & (r <= np.sqrt(2 * D / np.sqrt(3)) + tol)
    K1z = 2 * m1.sum() * cell * R * R
    cache, out = {}, []

    def ref(p, q):
        if (p, q) not in cache:
            cache[(p, q)] = refine_peak(w, np.array([lx[p, q], ly[p, q]]), R)[0]
        return cache[(p, q)]

    for p, q in zip(*local_max(zre, m1, K1)):
        v1 = ref(p, q)
        n1 = np.linalg.norm(v1)
        cross, dot = v1[0] * ly - v1[1] * lx, v1[0] * lx + v1[1] * ly
        m2 = ann & (np.abs(cross - D) <= tol * n1) & (np.abs(dot) <= np.minimum(n1 ** 2, r ** 2) / 2 + tol * n1)
        K2z = 2 * m2.sum() * cell * R * R
        for s, t in zip(*local_max(zre, m2, K2)):
            v2 = ref(s, t)
            if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 0.1 * n1 * np.linalg.norm(v2):
                continue
            Bs = gauss_reduce(np.stack([v1, v2], 1))
            if np.linalg.det(Bs) < 0:
                Bs = Bs[:, ::-1]
            out.append({"Bs": Bs, "T": dual_basis(Bs), "K1z": K1z, "K2z": K2z})
    return out


def dedup(cands, tol=None):
    """Merges candidates within d_F < tol (DEDUP_TOL) of each other, without chaining: each candidate joins the first
    kept representative closer than tol, otherwise it becomes a representative."""
    tol = DEDUP_TOL if tol is None else tol
    if not cands:
        return []
    D = dist_F(np.stack([c["T"] for c in cands]), np.stack([c["T"] for c in cands]))
    D = np.minimum(D, D.T)
    keep, copies = [], []
    for j in range(len(cands)):
        for k, i in enumerate(keep):
            if D[i, j] < tol:
                copies[k] += 1
                break
        else:
            keep.append(j)
            copies.append(1)
    return [dict(cands[i], copies=n) for i, n in zip(keep, copies)]


def run_one(job):
    import warnings
    warnings.filterwarnings("ignore")
    seed, split = job
    B, a, R, Rc, f = params(seed, split)
    w = point_cloud(seed, B, R, a)
    N = len(w)
    meta = np.array([seed, f, N, R, a], np.float64)
    cands = dedup(candidates(w, R, *TREE)) if N >= 3 else []
    cands = [refine(w, R, c) for c in cands]
    merged = dedup(cands)                                   # several candidates converge to the same lattice
    if merged:                                              # copies = sum of the original copies merged into each
        Tm = np.stack([m["T"] for m in merged])
        D = dist_F(np.stack([c["T"] for c in cands]), Tm)
        tot = np.zeros(len(merged))
        for c, row in zip(cands, D):
            tot[int(np.argmin(row))] += c["copies"]
        merged = [dict(m, copies=float(t)) for m, t in zip(merged, tot)]
    k = min(KNN, N - 1)
    if k >= 1 and merged:
        nbr = cKDTree(w).query(w, k=k + 1)[1][:, 1:]
        dw = (w[nbr] - w[:, None, :]).reshape(-1, 2)
    rows, imgs, ds, Ts = [], [], [], []
    for c in merged:
        T = c["T"]
        Ti = np.linalg.inv(T)
        x = fourier_features(w, R, c)
        cost, kk, reass, dummy = match_full(w, T, R)
        x["cost"], x["reassigned"], x["dummy"] = cost / N, reass, dummy
        x["copies"] = c["copies"]
        x["ll"], x["a_em"], x["move"] = c["ll"], min(c["a_em"], 2.0), min(c["move"], 2.0)
        d = lattice_distance(T, B)["d_F"]
        x["y"] = d < EPS
        u = w @ Ti.T
        im = [image((u + 0.5) % 1.0 - 0.5, -0.5, 0.5), image(dw @ Ti.T, -2.0, 2.0),
              image(u - kk, -0.8, 0.8) if kk is not None else np.zeros((32, 32))]
        rows.append(x); imgs.append(np.stack(im)); ds.append(d); Ts.append(T)
    add_relative(rows)
    if rows:
        lmax = max(max(x["ll"], -10.0) for x in rows)
        for x in rows:
            x["ll"] = max(x["ll"], -10.0)
            x["lpost"] = max(N * (x["ll"] - lmax), -50.0)
    n = len(rows)
    img = np.stack(imgs).astype(np.float16) if n else np.zeros((0, 3, 32, 32), np.float16)
    sc = (np.nan_to_num(np.array([[r[k] for k in SCAL] for r in rows], np.float64), posinf=10.0, neginf=-50.0)
          .astype(np.float32) if n else np.zeros((0, len(SCAL)), np.float32))
    y = np.array([r["y"] for r in rows], bool)
    return img, sc, y, np.array(ds, np.float32), np.array(Ts).reshape(-1, 2, 2), meta


def merge(out):
    """Joins the chunks <out>_<start>.npz into <out>.npz (consecutive seeds checked)."""
    parts = sorted(glob.glob(out + "_*.npz"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    P = [np.load(p) for p in parts]
    seeds = np.concatenate([p["meta"][:, 0] for p in P])
    assert np.all(np.diff(seeds) == 1), "missing or unordered chunks"
    offs, base = [np.array([0])], 0
    for p in P:
        offs.append(p["off"][1:] + base); base += int(p["off"][-1])
    cat = {k: np.concatenate([p[k] for p in P]) for k in ("img", "sc", "y", "d", "T", "meta")}
    np.savez(out + ".npz", off=np.concatenate(offs), scal=P[0]["scal"], **cat)
    print(f"joined {out}.npz: {len(seeds)} maps ({len(parts)} chunks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=tuple(SEED0), required=True)
    ap.add_argument("--n", type=int, default=0, help="number of maps")
    ap.add_argument("--start", type=int, default=None, help="first map of a chunk")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--merge", action="store_true", help="join the chunks <out>_<start>.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.merge:
        return merge(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    s0 = SEED0[args.split] + (args.start or 0)
    path = args.out + (f"_{args.start}.npz" if args.start is not None else ".npz")
    t0 = time.time()
    res = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(run_one, [(s, args.split) for s in range(s0, s0 + args.n)], chunksize=1)):
            res.append(r)
            if k % 500 == 0:
                print(f"  {k + 1}/{args.n}  ({time.time() - t0:.0f} s)", flush=True)
    counts = np.array([len(r[2]) for r in res])
    off = np.r_[0, np.cumsum(counts)]
    img, sc, y, d, T = (np.concatenate([r[i] for r in res]) for i in range(5))
    meta = np.stack([r[5] for r in res])
    np.savez(path, img=img, sc=sc, y=y, d=d, T=T, off=off, meta=meta, scal=np.array(SCAL))
    cover = np.array([y[off[i]:off[i + 1]].any() for i in range(len(res))])
    print(f"wrote {path}: {len(res)} maps, {len(y)} candidates (median {np.median(counts):.0f} per map), "
          f"coverage {cover.mean():.1%}, in {time.time() - t0:.0f} s")
    for f in sorted(set(np.round(meta[:, 1], 1))) if args.split != "train" else []:
        s = np.round(meta[:, 1], 1) == f
        print(f"  f = {f}: coverage {cover[s].mean():.1%}, median candidates {np.median(counts[s]):.0f}")


if __name__ == "__main__":
    main()
