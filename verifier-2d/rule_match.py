"""Candidate lattices from the Fourier map, and one-point-per-site matching between the cloud and a candidate.

A perturbed lattice has a property the Fourier map does not keep: **exactly one point per site**.
This module provides the candidate search and the matching used by the verifier, plus a standalone experiment
(main) where the lattice with the lowest matching cost is chosen directly.

"Fourier proposes, matching checks":
1. complex map and search zones (Hermite bound for v1, covolume bands for v2);
2. candidates: the K1 best local maxima of Re z in the v1 zone (a half-plane is enough, Re z(−λ) = Re z(λ)), then
   for each one the K2 best in its band (one of the two bands, same reason), refined by Newton;
3. each basis (v1, v2) gives a candidate lattice T (dual of the reduced basis); each point is matched to a
   distinct site of T (minimum-cost bipartite matching, cost = squared distance). For the true lattice the cost per
   point is about 2σ² = a; for a wrong one, points fall anywhere in the cells and cannot share a
   site, so the cost is higher;
4. the N_ICP best candidates are refined by ICP (matching, then least squares w ≈ T k, twice);
5. answer: the T with minimal cost. Certification: Δ = N (C₂ − C₁) / C₁, with C₂ the best cost among candidates
   that give a different lattice (d > 0.1). Δ is dimensionless and does not use a.
**Coverage** is also measured (is the true lattice among the initial candidates?): if the choice is right,
the limit becomes the Fourier proposal, not the verification.

Usage: python3 rule_match.py --data data2/test_iid.npz --ref <reference.jsonl> --out results/match
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import M_grid, refine_peak, gauss_reduce, dual_basis, lattice_distance  # noqa: E402
from nn_data2 import point_cloud, LAM  # noqa: E402
from run_mc import LAM_MIN  # noqa: E402

EPS = 0.1
K1, K2, N_ICP = 12, 6, 5


def sites(T, Rmax):
    """Sites n = T k of the lattice T in the disc of radius Rmax, with their integer coordinates k."""
    kmax = int(np.ceil(np.linalg.norm(np.linalg.inv(T), 2) * Rmax)) + 1
    g = np.arange(-kmax, kmax + 1)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    K = np.stack([kx.ravel(), ky.ravel()], 1).astype(float)
    P = K @ T.T
    keep = (P ** 2).sum(1) <= Rmax ** 2
    return P[keep], K[keep]


def match(w, T, R):
    """Minimal cost (sum of squared distances) of a matching of the points w to distinct sites of T, and the matched k."""
    P, K = sites(T, R + 2.0)
    tree = cKDTree(P)
    for cut in (1.5, 2.5, 4.0):
        nb = tree.query_ball_point(w, cut)
        lens = np.fromiter((len(x) for x in nb), int, len(nb))
        if (lens == 0).any():
            continue
        rows = np.repeat(np.arange(len(w)), lens)
        cols = np.concatenate([np.asarray(x, int) for x in nb])
        d2 = ((w[rows] - P[cols]) ** 2).sum(1) + 1e-12
        try:
            r, c = min_weight_full_bipartite_matching(csr_matrix((d2, (rows, cols)), shape=(len(w), len(P))))
        except ValueError:
            continue
        kk = np.empty((len(w), 2)); kk[r] = K[c]
        return float(((w[r] - P[c]) ** 2).sum()), kk
    return np.inf, None


def match_robust(w, T, R, cut=1.5, C=1.0):
    """One-point-per-site matching that cannot stall.

    min_weight_full_bipartite_matching can take hours on some wrong candidate lattices (very long
    reassignment chains). Here each point also has a dummy site at fixed cost C
    (1 = a move of a whole cell): a complete matching always exists and the chains stay short.
    For the right lattice the dummy site is almost never used and the cost is that of match(). Returns
    (total cost, k of each point's site (the nearest one for points sent to the dummy site), indices of the matched
    sites (−1 for the dummy site), sites P, coordinates K, nearest site of each point).
    """
    P, K = sites(T, R + 2.0)
    tree = cKDTree(P)
    near = tree.query(w)[1]
    n = len(w)
    nb = tree.query_ball_point(w, cut)
    lens = np.fromiter((len(x) for x in nb), int, n)
    rows = np.r_[np.repeat(np.arange(n), lens), np.arange(n)]
    cols = np.r_[np.concatenate([np.asarray(x, int) for x in nb]) if lens.sum() else np.zeros(0, int), len(P) + np.arange(n)]
    d2 = np.r_[((w[rows[:-n]] - P[cols[:-n]]) ** 2).sum(1) + 1e-12, np.full(n, C)]
    r, c = min_weight_full_bipartite_matching(csr_matrix((d2, (rows, cols)), shape=(n, len(P) + n)))
    col = np.empty(n, int); col[r] = c
    dummy = col >= len(P)
    site = np.where(dummy, -1, col)
    real = ~dummy
    cost = float(((w[real] - P[col[real]]) ** 2).sum() + C * dummy.sum())
    kk = K[np.where(dummy, near, col)]
    return cost, kk, site, P, K, near


def icp(w, T, R, iters=2):
    c, kk = match(w, T, R)
    for _ in range(iters):
        if kk is None:
            break
        T2 = np.linalg.lstsq(kk, w, rcond=None)[0].T          # w ≈ T k
        c2, kk2 = match(w, T2, R)
        if not c2 < c:
            break
        T, c, kk = T2, c2, kk2
    return T, c


def local_max(F, mask, k):
    Fm = np.where(mask, F, -np.inf)
    mx = maximum_filter(Fm, size=3, mode="constant", cval=-np.inf)
    i, j = np.nonzero((Fm == mx) & np.isfinite(Fm))
    o = np.argsort(-Fm[i, j])[:k]
    return i[o], j[o]


def run_one(job):
    import warnings
    warnings.filterwarnings("ignore")
    meta, B = job
    seed, a, R, Rc = int(meta[0]), meta[1], meta[2], meta[3]
    w = point_cloud(seed, B, R, a)
    N = len(w)
    G = M_grid(w, R, Lam=LAM, keep_complex=True)
    zre = np.real(G.C) * np.pi * R * R / np.sqrt(N)
    lx, ly = G.lx, G.ly
    r = np.hypot(lx, ly)
    D, tol = N / (np.pi * R * R), 1.0 / R
    ann = (r >= LAM_MIN) & (r <= LAM)
    half = (lx > 0) | ((lx == 0) & (ly > 0))
    m1 = ann & half & (r <= np.sqrt(2 * D / np.sqrt(3)) + tol)
    cands = []
    for p, q in zip(*local_max(zre, m1, K1)):
        v1, _ = refine_peak(w, np.array([lx[p, q], ly[p, q]]), R)
        n1 = np.linalg.norm(v1)
        cross, dot = v1[0] * ly - v1[1] * lx, v1[0] * lx + v1[1] * ly
        m2 = ann & (np.abs(cross - D) <= tol * n1) & (np.abs(dot) <= np.minimum(n1 ** 2, r ** 2) / 2 + tol * n1)
        for s, t in zip(*local_max(zre, m2, K2)):
            v2, _ = refine_peak(w, np.array([lx[s, t], ly[s, t]]), R)
            if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 0.1 * n1 * np.linalg.norm(v2):
                continue
            Bs = gauss_reduce(np.stack([v1, v2], 1))
            if np.linalg.det(Bs) < 0:
                Bs = Bs[:, ::-1]
            cands.append(dual_basis(Bs))
    out = {"seed": seed, "f": round(R / Rc, 1), "R": R, "a": a, "N": N, "n_cand": len(cands)}
    if not cands:
        out.update({"match": {"Z": -np.inf, "d": np.inf}, "cover": False, "c_true": np.nan})
        return out
    costs = np.array([match(w, T, R)[0] for T in cands])
    order = np.argsort(costs)
    pool = [icp(w, cands[i], R)[::-1] for i in order[:N_ICP]] + [(costs[i], cands[i]) for i in order[N_ICP:]]
    pool.sort(key=lambda t: t[0])
    c1, T1 = pool[0]
    c2 = np.inf
    for c, T in pool[1:]:
        if lattice_distance(T, T1)["d_F"] > EPS:
            c2 = c
            break
    out["match"] = {"Z": float(N * (c2 - c1) / c1) if np.isfinite(c2) else 1e9,
                    "d": float(lattice_distance(T1, B)["d_F"])}
    out["cover"] = bool(min(lattice_distance(T, B)["d_F"] for T in cands) < EPS)
    out["c_best"] = c1 / N
    out["c_true"] = match(w, B, R)[0] / N                 # cost per point of the true lattice (diagnostic)
    out["c_wrong"] = (c2 / N) if np.isfinite(c2) else np.nan
    return out


def best_at(recs, m, target):
    Z = np.array([r[m]["Z"] for r in recs], float)
    ok = np.array([r[m]["d"] < EPS for r in recs])
    best = 0.0
    for c in np.unique(np.r_[-np.inf, Z[np.isfinite(Z)]]):
        s = Z >= c
        if np.mean(s & ~ok) <= target:
            best = max(best, float(np.mean(s & ok)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data2/test_iid.npz")
    ap.add_argument("--ref", required=True, help="per-map reference results (.jsonl) on the same seeds")
    ap.add_argument("--out", default="results/match")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=None, help="limit the number of maps (below R_c)")
    ap.add_argument("--fmax", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = np.load(args.data)
    meta, BL = d["meta"], d["B_L"]
    sel = [i for i in range(len(meta)) if round(meta[i][2] / meta[i][3], 1) <= args.fmax]
    if args.n:
        sel = sel[:args.n]
    t0 = time.time()
    recs = []
    with Pool(args.workers) as pool, open(os.path.join(args.out, "match.jsonl"), "w") as fh:
        for k, rec in enumerate(pool.imap_unordered(run_one, [(meta[i], BL[i]) for i in sel], chunksize=2)):
            recs.append(rec); fh.write(json.dumps(rec) + "\n")
            if k % 200 == 0:
                print(f"  {k + 1}/{len(sel)}  ({time.time() - t0:.0f} s)", flush=True)
    print(f"done in {time.time() - t0:.0f} s")
    ref = {r["seed"]: r for r in map(json.loads, open(args.ref))}
    for r in recs:
        for m in ("geo", "geo-phase", "net"):
            r[m] = ref[r["seed"]][m]
    low = [r for r in recs if r["f"] <= 1.0]
    M = ("geo", "geo-phase", "net", "match")
    L = ["# Fourier proposes, matching checks", "",
         f"{len(low)} maps below R_c (R/R_c = 0.6 to 1.0), covolume 1. "
         f"Candidates: {K1} for v1 × {K2} for v2, ICP on the {N_ICP} best. Success = d(T, L) < 0.1.", "",
         "## Rate of right lattices below R_c, at a fixed rate of wrong lattices", "",
         "| wrong ≤ | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
    for t in (0.005, 0.01, 0.02, 0.05, 0.10, 1.0):
        L.append(f"| {'no certification' if t == 1.0 else f'{t:.1%}'} | " + " | ".join(f"{best_at(low, m, t):.0%}" for m in M) + " |")
    L += ["", "## By R/R_c (no certification: right lattice; coverage = true lattice among the candidates)", "",
          "| R/R_c | n | geo-phase | reference | matching | coverage |", "|---|---|---|---|---|---|"]
    for f in sorted({r["f"] for r in low}):
        g = [r for r in low if r["f"] == f]
        L.append(f"| {f} | {len(g)} | " + " | ".join(f"{np.mean([x[m]['d'] < EPS for x in g]):.0%}" for m in ("geo-phase", "net", "match"))
                 + f" | {np.mean([x['cover'] for x in g]):.0%} |")
    ok = [r for r in low if r["match"]["d"] < EPS]
    L += ["", "## Matching cost per point (diagnostic)", "",
          f"- true lattice: median {np.nanmedian([r['c_true'] for r in low]):.3f} (expected ≈ a, median of a: {np.median([r['a'] for r in low]):.3f})",
          f"- best wrong lattice among the candidates: median {np.nanmedian([r['c_wrong'] for r in low]):.3f}",
          f"- when the true lattice is among the candidates, matching picks it in "
          f"{np.mean([r['match']['d'] < EPS for r in low if r['cover']]):.0%} of cases; total coverage {np.mean([r['cover'] for r in low]):.0%}",
          f"- candidates per map: median {np.median([r['n_cand'] for r in low]):.0f}"]
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "match.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
