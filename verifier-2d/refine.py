"""Refinement of each Fourier candidate by hard EM (one point per site), and its likelihood.

Model: each site n of the lattice gives exactly one point n + ξ (ξ ~ N(0, a/2 I)), and only the points that fall in
the window B_R are observed. The exact likelihood sums over all assignments points -> sites (a permanent). We keep
the best assignment instead:
    log p(W | T) ≈ max over injective σ of  Σ_i log φ(w_i − T k_σ(i)) + Σ_{free sites j} log P(T k_j + ξ ∉ B_R),
with φ the density of ξ. A free site in the middle of the window costs a lot (its point should be there), a free site
near the edge almost nothing. This one-point-per-site constraint is what carries the information when the noise is
strong: the mixture likelihood (each point drawn near any site) ignores it and often prefers a wrong lattice.

Hard EM, from a candidate T and a = 0.2: best assignment, then T and a by least squares on the assigned pairs
(w_i ≈ T k_i), repeated until the assignment no longer changes (at most 6 rounds). Fourier finds the right lattice
but not precisely enough: below R_c the raw candidates are often just outside the d_F < 0.1 tolerance. The refinement
brings them back (coverage from 87% to 98% at 0.4 R_c, from 70% to 90% at 0.3 R_c). Nothing from the true model is
used: only the points and R.

The assignment is solved on a sparse graph (point-site pairs with −log φ < CUT, the others are never chosen), which
gives the same optimum as the dense problem and is much faster on large maps; dense fallback if the sparse graph has
no complete assignment.
"""
import os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from scipy.special import log_ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, os.path.join(HERE, "..", "verifier-nd"))
sys.path.insert(0, HERE)
from lattice_fourier import gauss_reduce, dual_basis  # noqa: E402
from decision import dist_F  # noqa: E402
import latd  # noqa: E402

LLF = ("ll", "lpost", "a_em", "move")
CUT = 40.0                      # −log φ above this: the pair is never chosen


def assign(w, T, R, a):
    """Best one-point-per-site assignment. Returns (i, k, ll): points, integer coordinates of their sites, and
    log-likelihood per point; None if there is no complete assignment."""
    n = len(w)
    s = np.sqrt(a / 2)
    P, K = latd.lattice_points(T, R + 5 * s)
    if len(P) < n:
        return None
    lq = np.maximum(log_ndtr((np.linalg.norm(P, axis=1) - R) / s), -50.0)   # log P(free site): it leaves B_R
    rad = np.sqrt(max(a * (CUT - np.log(np.pi * a)), 1e-12))
    nb = cKDTree(P).query_ball_point(w, rad)
    lens = np.fromiter((len(x) for x in nb), int, n)
    if (lens == 0).any():
        return None
    rows = np.repeat(np.arange(n), lens)
    cols = np.concatenate([np.asarray(x, int) for x in nb])
    D = ((w[rows] - P[cols]) ** 2).sum(1) / a + np.log(np.pi * a)           # −log φ
    keep = D < CUT
    rows, cols, C = rows[keep], cols[keep], D[keep] + lq[cols[keep]]       # using site j makes it not free
    off = 1.0 - C.min()                                    # positive weights (a zero would be a missing edge); every
    G = csr_matrix((C + off, (rows, cols)), shape=(n, len(P)))   # point has one edge, so the shift changes nothing
    try:
        i, j = min_weight_full_bipartite_matching(G)
    except ValueError:
        Cd = np.full((n, len(P)), 1e6)
        Cd[rows, cols] = C
        Cd += lq[None] * (Cd >= 1e6)
        i, j = linear_sum_assignment(Cd)
        if (Cd[i, j] >= 1e5).any():
            return None
    Dij = ((w[i] - P[j]) ** 2).sum(1) / a + np.log(np.pi * a)
    ll = -(Dij.sum() + lq[j].sum() - lq.sum()) / n
    return i, K[j], float(ll)


def hard_fit(w, T, R, a=0.2, iters=6):
    """Hard EM: best assignment, then T and a by least squares, until the assignment no longer changes."""
    last = None
    for _ in range(iters):
        r = assign(w, T, R, a)
        if r is None or len(r[0]) < 3:
            return None
        i, k, _ = r
        key = k.tobytes()
        if key == last:
            break
        last = key
        k = k.astype(float)
        T = np.linalg.lstsq(k, w[i], rcond=None)[0].T          # w ≈ T k
        a = max(float(((w[i] - k @ T.T) ** 2).sum(1).mean()), 1e-4)
    r = assign(w, T, R, a)
    return None if r is None else (T, a, r[2])


def refine(w, R, c):
    """Refined candidate: new reduced dual basis Bs and basis T, estimated a, ll, and how far T moved. If the fit fails
    or degenerates (covolume outside [0.5, 2]), the raw candidate is kept with a = 0.2."""
    T0 = c["T"]
    r = hard_fit(w, T0, R)
    if r is None or not 0.5 <= abs(np.linalg.det(r[0])) <= 2.0:
        r0 = assign(w, T0, R, 0.2)
        return dict(c, a_em=0.2, ll=-10.0 if r0 is None else r0[2], move=0.0)
    T, a, ll = r
    Bs = gauss_reduce(dual_basis(T))
    if np.linalg.det(Bs) < 0:
        Bs = Bs[:, ::-1]
    T = dual_basis(Bs)
    return dict(c, Bs=Bs, T=T, a_em=a, ll=ll, move=float(dist_F(T0[None], T[None])[0, 0]))
