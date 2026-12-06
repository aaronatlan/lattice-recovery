"""
Fourier estimator of Yakir (IMRN 2022) for a perturbed lattice: simulation, computation
of M_R on a grid, peak detection and refinement, lattice reconstruction
and the lattice distance.

Conventions (those of the paper):
  * L = B Z^2 with covolume 1, W = {n + xi_n}, xi_n i.i.d. with density (1/(pi a)) exp(-|x|^2/a),
    so variance a/2 per coordinate and phi(lambda) = exp(-pi^2 a |lambda|^2).
  * M_R(lambda) = (1/|B_R|) sum_{w in W, |w| <= R} e(<w, lambda>),  e(t) = exp(2 i pi t).

Everything is numpy; scipy is used for refinement (BFGS) and the matrix logarithm.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.optimize import minimize
from scipy.linalg import logm

TWO_PI = 2.0 * np.pi

# ----------------------------------------------------------------------------
# Lattices
# ----------------------------------------------------------------------------

LATTICES = {
    # Z^2
    "Z2": np.eye(2),
    # second test lattice: A = [[2, 1/2], [0, 1/2]] (covolume 1); dual vectors of lengths 1/sqrt2 and sqrt2
    "yakir": np.array([[2.0, 0.5], [0.0, 0.5]]),
    # hexagonal, covolume 1
    "hex": np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]]) * (2 / np.sqrt(3)) ** 0.5,
}
for _t in (1.25, 1.5, 1.75, 2.0):
    # rectangular diag(1/t, t): dual diag(t, 1/t), lambda_2(L^*) = t
    LATTICES[f"rect{_t:g}"] = np.diag([1.0 / _t, _t])


def random_lattice(rng: np.random.Generator, lam2_max: float = 2.4) -> np.ndarray:
    """Covolume-1 lattice drawn from the Haar measure on SL_2(R)/SL_2(Z), then randomly rotated.

    Shape: tau = x + i y in the fundamental domain (|x| <= 1/2, |tau| >= 1) with the hyperbolic
    density dx dy / y^2; basis ((1, 0), (x, y)) / sqrt(y). Lattices whose dual has
    lambda_2 > lam2_max are rejected (too unbalanced for the window |lambda| <= Lam).
    """
    while True:
        y = (np.sqrt(3) / 2) / rng.uniform()          # density 1/y^2 on [sqrt3/2, inf)
        x = rng.uniform(-0.5, 0.5)
        if x * x + y * y < 1:
            continue
        B = np.array([[1.0, x], [0.0, y]]) / np.sqrt(y)
        th = rng.uniform(0, 2 * np.pi)
        Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        B = Rot @ B
        Bs = gauss_reduce(dual_basis(B))
        if np.sqrt((Bs ** 2).sum(0)).max() <= lam2_max:
            return B


def gauss_reduce(B: np.ndarray) -> np.ndarray:
    """Lagrange-Gauss reduced basis (columns): |b1| <= |b2|, |<b1,b2>| <= |b1|^2 / 2."""
    b1, b2 = B[:, 0].copy(), B[:, 1].copy()
    while True:
        if b1 @ b1 > b2 @ b2:
            b1, b2 = b2, b1
        mu = round((b1 @ b2) / (b1 @ b1))
        if mu == 0:
            break
        b2 = b2 - mu * b1
    return np.stack([b1, b2], axis=1)


def dual_basis(B: np.ndarray) -> np.ndarray:
    """Basis of the dual lattice: B^{-T}."""
    return np.linalg.inv(B).T


def phi(lam: np.ndarray, a: float) -> np.ndarray:
    """Characteristic function of the noise."""
    lam = np.asarray(lam, float)
    return np.exp(-np.pi ** 2 * a * (lam ** 2).sum(-1))


# ----------------------------------------------------------------------------
# Simulation of the process W ∩ B_R
# ----------------------------------------------------------------------------

def simulate(B: np.ndarray, R: float, a: float, rng: np.random.Generator) -> np.ndarray:
    """Points of W = {n + xi_n : n in B Z^2} that fall in the ball B_R (N x 2 array).

    All n = B k with |n| <= R + 6 sigma (sigma^2 = a/2) are generated, which is enough:
    the probability that a farther point lands in B_R is < 1e-8 per point.
    """
    sigma = np.sqrt(a / 2.0)
    Rmax = R + 6.0 * sigma
    # integer bounds on k: |k| <= ||B^{-1}||_op * Rmax
    kmax = int(np.ceil(np.linalg.norm(np.linalg.inv(B), 2) * Rmax)) + 1
    g = np.arange(-kmax, kmax + 1, dtype=float)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    K = np.stack([kx.ravel(), ky.ravel()], axis=1)
    n = K @ B.T
    n = n[(n ** 2).sum(1) <= Rmax ** 2]
    w = n + rng.normal(0.0, sigma, n.shape)
    return w[(w ** 2).sum(1) <= R ** 2]


# ----------------------------------------------------------------------------
# Exact M_R at a few points, and on a grid by NUFFT (Gaussian gridding)
# ----------------------------------------------------------------------------

def M_exact(w: np.ndarray, lam: np.ndarray, R: float) -> np.ndarray:
    """M_R(lambda) by direct summation, lam of shape (..., 2). Cost N x (number of lambdas)."""
    lam = np.asarray(lam, float)
    shp = lam.shape[:-1]
    L = lam.reshape(-1, 2)
    vol = np.pi * R ** 2
    out = np.empty(len(L), complex)
    chunk = max(1, int(2e7 // max(len(w), 1)))
    for i in range(0, len(L), chunk):
        ph = w @ L[i:i + chunk].T  # N x c
        out[i:i + chunk] = np.exp(1j * TWO_PI * ph).sum(0) / vol
    return out.reshape(shp)


@dataclass
class Grid:
    """|M_R| on the grid lambda = k / P, |lambda| <= Lam."""
    P: float            # period (grid step 1/P)
    kmax: int           # indices k from -kmax to kmax
    A: np.ndarray       # |M_R| (2 kmax + 1)^2
    lx: np.ndarray      # lambda_x coordinates of the grid
    ly: np.ndarray
    N: int
    R: float
    C: np.ndarray | None = None   # complex M_R (if keep_complex=True)

    @property
    def step(self):
        return 1.0 / self.P


def M_grid(w: np.ndarray, R: float, Lam: float = 1.5, oversample: float = 4.0,
           Msp: int = 6, tau_factor: float = 1.0, keep_complex: bool = False) -> Grid:
    """|M_R| on the grid k/P, P = oversample * R (step 1/P), for |lambda| <= Lam.

    Method: type-1 NUFFT by Gaussian gridding (Dutt-Rokhlin, Greengard-Lee).
    Each point w is spread over the (2 Msp + 1)^2 neighbouring cells of a grid with
    step h = 1 / (4 Lam) (2x oversampling in frequency) with the kernel
    exp(-|x|^2 / (4 tau)), tau = tau_factor * h^2; FFT; division by the transform of the
    kernel 4 pi tau exp(-4 pi^2 tau |lambda|^2). With tau = h^2 and Msp = 6, the aliasing
    error is exp(-2 pi^2) ~ 3e-9 and the truncation error exp(-Msp^2/4) ~ 1e-4 per point,
    amplified by at most exp(4 pi^2 tau Lam^2) ~ 12; the errors of the N points add up
    incoherently, giving a relative error ~1e-3 on the noise floor N^{-1/2} (validate.py: 1e-5).
    """
    # P slightly offset from 4R so that the points of Z^2 (and L^*) do not fall exactly
    # on the grid, which would make the "no refinement" accuracy artificially zero.
    P = oversample * R + 0.371
    h = 1.0 / (4.0 * Lam)
    Mr = int(np.ceil(P / h))
    Mr += Mr % 2
    h = P / Mr
    tau = tau_factor * h ** 2
    kmax = int(np.floor(Lam * P))
    assert kmax <= Mr // 4, "insufficient oversampling"

    # positions brought back into [0, P)
    x = np.mod(w + P / 2.0, P)
    j0 = np.floor(x / h).astype(np.int64)      # base cell
    dx = x - j0 * h                             # offset in [0, h)
    # separable kernel: weights for offsets -Msp..Msp
    offs = np.arange(-Msp, Msp + 1)
    ex = np.exp(-((dx[:, 0, None] - offs * h) ** 2) / (4 * tau))  # N x (2Msp+1)
    ey = np.exp(-((dx[:, 1, None] - offs * h) ** 2) / (4 * tau))
    # accumulation: one bincount per batch of offsets (one bincount per offset would be
    # dominated by allocating an Mr^2 array each time)
    grid = np.zeros(Mr * Mr)
    jy_all = [np.mod(j0[:, 1] + oy, Mr) for oy in offs]
    per_chunk = max(1, int(1.5e7 // (len(w) * len(offs))))   # offset rows per batch
    for c0 in range(0, len(offs), per_chunk):
        idx_list, wt_list = [], []
        for ix in range(c0, min(c0 + per_chunk, len(offs))):
            jx = np.mod(j0[:, 0] + offs[ix], Mr) * Mr
            for iy in range(len(offs)):
                idx_list.append(jx + jy_all[iy])
                wt_list.append(ex[:, ix] * ey[:, iy])
        grid += np.bincount(np.concatenate(idx_list), weights=np.concatenate(wt_list), minlength=Mr * Mr)
    grid = grid.reshape(Mr, Mr)
    F = np.fft.rfft2(grid)                      # F[k] = sum_x grid(x) e(-<x,k>/Mr), ky in [0, Mr/2]
    del grid
    # we want sum_j e(+<w_j, k/P>): conjugate; indices k in [-kmax, kmax]^2, the half ky < 0
    # by Hermitian symmetry F[-k] = conj(F[k]) (the grid is real)
    idx = np.arange(-kmax, kmax + 1)
    Fk = np.empty((2 * kmax + 1, 2 * kmax + 1), complex)
    pos = idx >= 0
    Fk[:, pos] = np.conj(F[np.ix_(idx % Mr, idx[pos])])
    Fk[:, ~pos] = F[np.ix_((-idx) % Mr, -idx[~pos])]
    del F
    lx, ly = np.meshgrid(idx / P, idx / P, indexing="ij")
    # sum over the grid = (1/h^2) x integral: Fourier coefficient of the kernel / h^2
    ghat = (4 * np.pi * tau / h ** 2) * np.exp(-4 * np.pi ** 2 * tau * (lx ** 2 + ly ** 2))
    # the shift x = w + P/2 multiplies by e(<P/2, k/P>) = (-1)^{kx + ky}: no effect on the modulus
    A = np.abs(Fk) / ghat / (np.pi * R ** 2)
    C = None
    if keep_complex:
        sgn = np.where((idx[:, None] + idx[None, :]) % 2 == 0, 1.0, -1.0)
        C = sgn * Fk / ghat / (np.pi * R ** 2)
    return Grid(P=P, kmax=kmax, A=A, lx=lx, ly=ly, N=len(w), R=R, C=C)


# ----------------------------------------------------------------------------
# Noise floor and peak detection
# ----------------------------------------------------------------------------

def noise_threshold(N: int, R: float, Lam: float, Lam_min: float, pfa: float = 0.05) -> float:
    """Noise floor (lowest level of the algorithm), a function of N and R only.

    Away from L^*, M_R is approximately complex Gaussian with variance 1/N, so N |M_R|^2 ~ Exp(1), and
    the maximum over K independent cells satisfies P(max > sqrt((log K + u)/N)) ~ 1 - exp(-e^{-u}) ~ e^{-u}.
    Here K = annulus area x R^2 and u = log(1/pfa), pfa = 5%. Measured a posteriori on the
    11,235 Monte Carlo runs: the effective number of independent cells is
    rather K_eff = area x N = pi R^2 x area (the correlation cell of the field has area 1/N, Parseval on
    the indicator of the disc), so that N max^2 = log K_eff + 0.85 on average (Gumbel: log K_eff + 0.58) and
    the noise exceeds this floor in 20% of runs, not 5%. It is still a sound floor
    (it does not depend on a, and the crossing radius R_c uses the same formula, so the ratios
    R_90 / R_c are consistent); an exact 5% floor would be sqrt((log K_eff + 3)/N), 3% higher.
    """
    K = np.pi * (Lam ** 2 - Lam_min ** 2) * R ** 2
    return np.sqrt((np.log(K) + np.log(1.0 / pfa)) / N)


def local_maxima(G: Grid, Lam: float, Lam_min: float, level: float):
    """Local maxima (3x3) of |M_R| on the annulus Lam_min <= |lambda| <= Lam, above level."""
    A = G.A
    r2 = G.lx ** 2 + G.ly ** 2
    ann = (r2 >= Lam_min ** 2) & (r2 <= Lam ** 2)
    core = A[1:-1, 1:-1]
    ismax = np.ones_like(core, bool)
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            if sx == 0 and sy == 0:
                continue
            ismax &= core >= A[1 + sx:A.shape[0] - 1 + sx, 1 + sy:A.shape[1] - 1 + sy]
    sel = np.zeros_like(A, bool)
    sel[1:-1, 1:-1] = ismax
    sel &= ann & (A >= level)
    i, j = np.nonzero(sel)
    return np.stack([G.lx[i, j], G.ly[i, j]], 1), A[i, j]


def refine_peak(w: np.ndarray, lam0: np.ndarray, R: float, max_shift: float = 1.0,
                iters: int = 8) -> tuple[np.ndarray, float]:
    """Maximizes |M_R(lambda)|^2 (exact sum) by Newton's method starting from lam0.

    We work in the variable u = R (lambda - lam0), where the peak has width ~1; gradient and
    Hessian are analytic (M_i = (2 i pi / R) <w_i e>, M_ij = (2 i pi / R)^2 <w_i w_j e>). If the
    Hessian is not negative definite, a bounded gradient step is taken. If the optimum moves more
    than max_shift / R away from the start (jump to another maximum), lam0 is kept.
    """
    vol = np.pi * R ** 2
    lam0 = np.asarray(lam0, float)
    c = 2j * np.pi / R
    u = np.zeros(2)
    best_u, best_f = u.copy(), None
    for _ in range(iters):
        e = np.exp(1j * TWO_PI * (w @ (lam0 + u / R)))
        M = e.sum() / vol
        we = w * e[:, None]
        Mi = c * we.sum(0) / vol
        Mij = c * c * (we.T @ w) / vol
        f = abs(M) ** 2
        g = 2.0 * np.real(np.conj(M) * Mi)
        H = 2.0 * np.real(np.outer(np.conj(Mi), Mi) + np.conj(M) * Mij)
        if best_f is None or f > best_f:
            best_u, best_f = u.copy(), f
        ev = np.linalg.eigvalsh(H)
        if ev.max() < 0:
            step = -np.linalg.solve(H, g)
        else:
            step = g / (np.linalg.norm(g) + 1e-300) * 0.1
        if np.linalg.norm(step) > 0.5:
            step *= 0.5 / np.linalg.norm(step)
        u = u + step
        if np.linalg.norm(step) < 1e-7:
            break
    if np.linalg.norm(best_u) > max_shift:
        e = np.exp(1j * TWO_PI * (w @ lam0))
        return lam0, float(abs(e.sum()) / vol)
    return lam0 + best_u / R, float(np.sqrt(best_f))


def suppress(peaks: list, radius: float) -> list:
    """Non-maximum suppression: keep a peak if no higher peak lies within radius
    (removes the Airy side lobes, located at (k + 3/4)/(2R) from the main peak)."""
    kept = []
    for p, h in sorted(peaks, key=lambda t: -t[1]):
        if all(np.linalg.norm(p - q) > radius for q, _ in kept):
            kept.append((p, h))
    return kept


def dual_points_in_disc(Bs: np.ndarray, Lam: float) -> np.ndarray:
    """All points m of the dual lattice with basis Bs such that 0 < |m| <= Lam."""
    kmax = int(np.ceil(np.linalg.norm(np.linalg.inv(Bs), 2) * Lam)) + 1
    g = np.arange(-kmax, kmax + 1)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    K = np.stack([kx.ravel(), ky.ravel()], 1).astype(float)
    m = K @ Bs.T
    r = np.sqrt((m ** 2).sum(1))
    return m[(r > 1e-9) & (r <= Lam)]


def noise_stats(G: Grid, dual_pts: np.ndarray, Lam: float, Lam_min: float, excl: float = 4.0):
    """rms and max of |M_R| on the annulus, outside discs of radius excl/R around the points of L^*
    (peaks and their side lobes)."""
    r2 = G.lx ** 2 + G.ly ** 2
    mask = (r2 >= Lam_min ** 2) & (r2 <= Lam ** 2)
    for p in dual_pts:
        mask &= ((G.lx - p[0]) ** 2 + (G.ly - p[1]) ** 2) > (excl / G.R) ** 2
    v = G.A[mask]
    if len(v) == 0:                     # very small R: the exclusion discs cover the whole annulus
        return float("nan"), float("nan"), 0
    return float(np.sqrt((v ** 2).mean())), float(v.max()), int(mask.sum())


# ----------------------------------------------------------------------------
# Lattice reconstruction and lattice distance
# ----------------------------------------------------------------------------

def dual_basis_from_peaks(peaks: np.ndarray, heights: np.ndarray, collinear_tol: float = 0.1):
    """Basis of the estimated dual from the detected peaks (positions away from the origin, heights).

    Rule (= the original sequential algorithm, levels lowered one by one): m1 = highest peak, m2 = highest peak
    not collinear with m1, then Gauss-reduced basis. Rationale: phi decreases with |lambda|, so on the true dual the two vectors
    of a reduced basis are the highest peaks among independent directions (for a
    reduced basis, |m2| <= |m1 ± m2|), and a false (noise) peak is only chosen if it exceeds a true
    peak. This rule is more robust to false alarms than "the two shortest peaks".
    The pairs ±lambda are redundant (|M_R(-lambda)| = |M_R(lambda)|).
    Returns None if fewer than two independent directions were detected.
    """
    if len(peaks) == 0:
        return None
    order = np.argsort(-np.asarray(heights))
    reps = []
    for i in order:
        p = peaks[i]
        if all(np.linalg.norm(p - r) > 1e-9 and np.linalg.norm(p + r) > 1e-9 for r in reps):
            reps.append(p)
    m1 = reps[0]
    m2 = None
    for v in reps[1:]:
        if abs(m1[0] * v[1] - m1[1] * v[0]) > collinear_tol * np.linalg.norm(m1) * np.linalg.norm(v):
            m2 = v
            break
    if m2 is None:
        return None
    Bs = gauss_reduce(np.stack([m1, m2], 1))
    if np.linalg.det(Bs) < 0:
        Bs = Bs[:, ::-1]
    return Bs


def _sl2z_candidates(bound: int = 3):
    g = np.arange(-bound, bound + 1)
    a, b, c, d = np.meshgrid(g, g, g, g, indexing="ij")
    det = a * d - b * c
    sel = det == 1
    G = np.stack([a[sel], b[sel], c[sel], d[sel]], 1).reshape(-1, 2, 2).astype(float)
    return G


_SL2Z = _sl2z_candidates(3)


def lattice_distance(B_T: np.ndarray, B_L: np.ndarray) -> dict:
    """Lattice distance between T = B_T Z^2 and L = B_L Z^2.

    d(T, L) = min_gamma delta(B_T gamma B_L^{-1}), with delta(M) ~ ||M - I||_F (factor between 1/2
    and 1.39, by the local formula). Returns
      d_F     = min_gamma ||M - I||_F, without imposing the covolume of T (GL_2(R)/GL_2(Z) version,
                same construction: this is the main measure, it includes the scale error);
      d_log   = ||log M||_F at the same gamma (length of the path exp(t log M), >= exact distance);
      d_F_SL  = the same after normalizing T to covolume 1 (SL_2 version,
                if one uses the fact that L has covolume 1);
      scale   = |det B_T|^{1/2} - 1, the relative scale error.
    The minimum is searched over the gamma in SL_2(Z) with entries in {-3..3} (orientation is
    fixed by det > 0): enough as soon as T is close to L, since the optimal gamma is then the one
    that matches the reduced bases.
    """
    detT = np.linalg.det(B_T)
    scale = np.sqrt(abs(detT)) - 1.0
    BT = B_T if detT > 0 else B_T[:, ::-1]
    BL = B_L if np.linalg.det(B_L) > 0 else B_L[:, ::-1]
    BLinv = np.linalg.inv(BL)

    def best(B):
        Ms = B @ _SL2Z @ BLinv                  # (n, 2, 2)
        E = Ms - np.eye(2)
        dF = np.sqrt((E ** 2).sum((1, 2)))
        i = int(np.argmin(dF))
        return float(dF[i]), Ms[i]

    dF, M = best(BT)
    dF_SL, _ = best(BT / np.sqrt(abs(detT)))
    try:
        dlog = float(np.linalg.norm(np.real(logm(M)), "fro"))
    except Exception:
        dlog = float("nan")
    return {"d_F": dF, "d_log": dlog, "d_F_SL": dF_SL, "scale": float(scale), "M": M}


# ----------------------------------------------------------------------------
# L'estimateur complet
# ----------------------------------------------------------------------------

@dataclass
class Result:
    N: int
    threshold: float
    noise_rms: float
    noise_max: float
    n_cells: int
    peaks_true_height: list          # exact |M_R| at the vectors of the reduced dual basis
    peaks_true_height_grid: list     # max grid value in the neighbourhood (for the grid loss)
    detected: list                   # detected peaks (refined position, height), above the floor
    success_basis: bool              # two directions detected
    v1: list | None = None           # original algorithm: first peak away from the origin, and the level where it appears
    tau1: float = float("nan")
    v2: list | None = None           # first peak not aligned with v1, and its level
    tau2: float = float("nan")
    d_F: float = float("inf")
    d_log: float = float("inf")
    d_F_grid: float = float("inf")   # without sub-grid refinement
    d_F_SL: float = float("inf")     # covolume of T normalized to 1
    scale: float = float("nan")
    B_T: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


LEVELS = [0.5 * 0.7 ** k for k in range(40)]   # levels of the original algorithm: 1/2 then x 0.7 at each step


def level_reached(h: float, floor: float) -> float:
    """First level of the ladder (0.5; 0.35; ...; then the floor) below height h."""
    for t in LEVELS:
        if t <= floor:
            break
        if h >= t:
            return t
    return floor if h >= floor else float("nan")


def estimate(w: np.ndarray, R: float, B_L: np.ndarray, Lam: float = 1.6, Lam_min: float = 0.3,
             pfa: float = 0.05, oversample: float = 4.0, refine: bool = True, excl_factor: float = 4.0) -> Result:
    """The original sequential Fourier algorithm, and the distance to the true lattice L = B_L Z^2.

    1. map |M_R| on |lambda| <= Lam (NUFFT, step 1/(4R)), origin excluded (|lambda| < Lam_min);
    2. noise floor = calibrated threshold noise_threshold (depends on N and R, not on a);
    3. lower the levels 1/2, 0.35, 0.245, ... down to the floor; the first peak that appears is v1;
       continue until the first peak not collinear with v1: that is v2;
    4. T^* = reduced basis of (v1, v2), T = (T^*)^*, and d(T, L) by the lattice distance.
    Since levels are lowered one by one, "first peak" = highest peak: v1 is the highest peak
    away from the origin above the floor, v2 the highest non-collinear one. Candidates are the local maxima of
    the grid (side lobes removed), refined by Newton on the exact sum.
    """
    N = len(w)
    G = M_grid(w, R, Lam=Lam, oversample=oversample)
    Bs_true = gauss_reduce(dual_basis(B_L))
    dual_pts = dual_points_in_disc(Bs_true, Lam + 0.3)
    thr = noise_threshold(N, R, Lam, Lam_min, pfa)
    rms, nmax, ncells = noise_stats(G, dual_pts, Lam, Lam_min)
    h_true = np.abs(M_exact(w, Bs_true.T, R)).tolist()
    hg = []
    for p in Bs_true.T:
        m = ((G.lx - p[0]) ** 2 + (G.ly - p[1]) ** 2) <= (1.0 / R) ** 2
        hg.append(float(G.A[m].max()) if m.any() else 0.0)

    # Side-lobe exclusion radius. The default 4/R can exceed the distance between two neighbouring dual peaks
    # at small R (1.31 for a shear of 0.15, so any R < 3.05) and then erases a peak the basis needs.
    # 2/R still removes the first three Airy side lobes (maxima at about 0.82/R, 1.34/R and 1.85/R).
    excl = excl_factor / R
    cand, cand_h = local_maxima(G, Lam, Lam_min, 0.8 * thr)
    cands = suppress([(cand[i], cand_h[i]) for i in range(len(cand))], excl)[:15]
    detected_grid = [(p, h) for p, h in cands if h >= thr]
    refined = [refine_peak(w, p, R) for p, _ in cands] if refine else cands
    detected = suppress([(p, h) for p, h in refined if h >= thr], excl)
    res = Result(N=N, threshold=thr, noise_rms=rms, noise_max=nmax, n_cells=ncells,
                 peaks_true_height=h_true, peaks_true_height_grid=hg,
                 detected=[(p.tolist(), h) for p, h in detected], success_basis=False)
    if detected:
        order = sorted(detected, key=lambda t: -t[1])
        v1, h1 = order[0]
        res.v1, res.tau1 = v1.tolist(), level_reached(h1, thr)
        for v, h in order[1:]:
            if abs(v1[0] * v[1] - v1[1] * v[0]) > 0.1 * np.linalg.norm(v1) * np.linalg.norm(v):
                res.v2, res.tau2 = v.tolist(), level_reached(h, thr)
                break
    Bs = dual_basis_from_peaks(np.array([p for p, _ in detected]), np.array([h for _, h in detected])) if detected else None
    if Bs is not None:
        res.success_basis = True
        B_T = dual_basis(Bs)
        res.B_T = B_T
        dist = lattice_distance(B_T, B_L)
        res.d_F, res.d_log, res.d_F_SL, res.scale = dist["d_F"], dist["d_log"], dist["d_F_SL"], dist["scale"]
    Bsg = dual_basis_from_peaks(np.array([p for p, _ in detected_grid]), np.array([h for _, h in detected_grid])) if detected_grid else None
    if Bsg is not None:
        res.d_F_grid = lattice_distance(dual_basis(Bsg), B_L)["d_F"]
    return res
