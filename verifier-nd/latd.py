"""Tools in any dimension d, to extend the "Fourier proposes, a learned model chooses" method to R^d.

Same conventions as in 2D (fourier/lattice_fourier.py, verifier-2d/):
- W = {n + ξ_n : n ∈ L} ∩ B_R, ξ_n Gaussian with variance a/2 per coordinate, so φ(λ) = exp(−π² a |λ|²);
- L has covolume 1 (and so does its dual); bases in columns; z(λ) = S(λ) / √N with S(λ) = Σ_w e^{2iπ⟨λ, w⟩}, so that
  the noise has mean square 1 and a true peak is √N φ(λ) on average (real positive, known origin);
- R_c: N φ(λ_d)² = log K + log(1/pfa), N = V_d R^d, K = vol(annulus LAM_MIN ≤ |λ| ≤ LAM) × R^d, λ_d = d-th successive
  minimum of the dual (the weakest basis peak); in d = 2 this is nn_data2.R_crit;
- success: lattice distance, min over γ ∈ GL_d(Z) of ||B_T γ B_L^{-1} − I||_F, below 0.1.
"""
from math import gamma, pi
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

TWO_PI = 2.0 * np.pi
LAM, LAM_MIN, PFA = 1.6, 0.3, 0.05
HERMITE = {2: 2 / np.sqrt(3), 3: 2 ** (1 / 3), 4: np.sqrt(2), 5: 8 ** (1 / 5)}   # constantes d'Hermite γ_d


def vol_ball(d, R=1.0):
    return pi ** (d / 2) / gamma(d / 2 + 1) * R ** d


# ------------------------------------------------------------------------------------------------ lattices
def lll(B, delta=0.99):
    """LLL reduction of a basis in columns. Returns (reduced basis, unimodular U) with reduced basis = B @ U."""
    B = np.array(B, float)
    d = B.shape[1]
    U = np.eye(d)

    def gso(B):
        Q, mu, n2 = np.zeros_like(B), np.zeros((d, d)), np.zeros(d)
        for i in range(d):
            v = B[:, i].copy()
            for j in range(i):
                mu[i, j] = (B[:, i] @ Q[:, j]) / n2[j]
                v -= mu[i, j] * Q[:, j]
            Q[:, i], n2[i] = v, v @ v
        return mu, n2

    mu, n2 = gso(B)
    k, it = 1, 0
    while k < d and it < 1000:
        it += 1
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q:
                B[:, k] -= q * B[:, j]
                U[:, k] -= q * U[:, j]
                mu, n2 = gso(B)
        if n2[k] >= (delta - mu[k, k - 1] ** 2) * n2[k - 1]:
            k += 1
        else:
            B[:, [k - 1, k]] = B[:, [k, k - 1]]
            U[:, [k - 1, k]] = U[:, [k, k - 1]]
            mu, n2 = gso(B)
            k = max(k - 1, 1)
    return B, np.rint(U)


def dual_basis(B):
    return np.linalg.inv(B).T


def short_vectors(B, c=None):
    """Short vectors of the lattice B Z^d (coefficients |k_i| ≤ c on an LLL basis), sorted by norm, without 0."""
    d = B.shape[1]
    c = c or (3 if d <= 3 else 2)
    Br, _ = lll(B)
    g = np.arange(-c, c + 1)
    K = np.stack(np.meshgrid(*([g] * d), indexing="ij"), -1).reshape(-1, d)
    V = K @ Br.T
    n = np.linalg.norm(V, axis=1)
    o = np.argsort(n)[1:]
    return V[o], n[o]


def successive_minima(B):
    """λ_1, ..., λ_d of the lattice B Z^d (exact for d ≤ 4 on an LLL basis, in practice)."""
    V, n = short_vectors(B)
    d = B.shape[1]
    out, S = [], np.zeros((0, d))
    for v, x in zip(V, n):
        T = np.vstack([S, v])
        if np.linalg.matrix_rank(T, tol=1e-9) > len(S):
            S = T
            out.append(x)
            if len(out) == d:
                break
    return np.array(out)


def random_lattice(rng, d, lam_max=1.3, lam1_min=0.45):
    """Covolume-1 lattice: Gaussian matrix (rotation-invariant law) scaled to determinant 1, LLL-reduced.
    Lattices whose dual has λ_d > lam_max (peaks outside the window |λ| ≤ LAM) or λ_1 < lam1_min
    (peak in the excluded central zone) are rejected. This is not the Haar measure on SL_d(R)/SL_d(Z) (used in 2D), but
    rejection on λ_d bounds the shape of the lattice in the same way."""
    while True:
        B = rng.normal(size=(d, d))
        det = np.linalg.det(B)
        if abs(det) < 1e-6:
            continue
        if det < 0:
            B[:, 0] *= -1
        B /= abs(det) ** (1 / d)
        B, _ = lll(B)
        lam = successive_minima(dual_basis(B))
        if lam[-1] <= lam_max and lam[0] >= lam1_min:
            return B


# ------------------------------------------------------------------------------------------------ simulation
def simulate(B, R, a, rng):
    """Points of W = {n + ξ_n} in the ball B_R of R^d (N × d array)."""
    d = B.shape[1]
    sigma = np.sqrt(a / 2.0)
    Rmax = R + 6.0 * sigma
    P, _ = lattice_points(B, Rmax)
    w = P + rng.normal(0.0, sigma, P.shape)
    return w[(w ** 2).sum(1) <= R * R]


def lattice_points(T, Rmax):
    """Points n = T k of the lattice in the ball of radius Rmax, and their integer coordinates k (basis T as given)."""
    d = T.shape[1]
    Tr, U = lll(T)
    kmax = int(np.ceil(np.linalg.norm(np.linalg.inv(Tr), 2) * Rmax)) + 1
    g = np.arange(-kmax, kmax + 1, dtype=float)
    Kr = np.stack(np.meshgrid(*([g] * d), indexing="ij"), -1).reshape(-1, d)
    P = Kr @ Tr.T
    keep = (P ** 2).sum(1) <= Rmax ** 2
    P, Kr = P[keep], Kr[keep]
    K = Kr @ U.T                       # T (U k_r) = Tr k_r: coordinates in the original basis T
    return P, np.rint(K)


def R_crit(B, a, pfa=PFA, Lam=LAM, Lam_min=LAM_MIN):
    """R_c in dimension d for a lattice of covolume |det B|."""
    d = B.shape[1]
    covol = abs(np.linalg.det(B))
    lam_d = successive_minima(dual_basis(B))[-1]
    peak2 = np.exp(-2 * np.pi ** 2 * a * lam_d ** 2)
    shell = vol_ball(d, Lam) - vol_ball(d, Lam_min)
    Rs = np.geomspace(1.0, 2000.0, 20000)
    lhs = vol_ball(d, 1.0) * Rs ** d * peak2 / covol
    rhs = np.log(shell * Rs ** d) + np.log(1 / pfa)
    i = int(np.argmax(lhs >= rhs))
    return float(Rs[i]) if lhs[-1] >= rhs[-1] else float("inf")


def noise_floor(R, d, Lam=LAM, Lam_min=LAM_MIN, pfa=PFA):
    """Noise floor in units of z: √(log K + log(1/pfa))."""
    K = (vol_ball(d, Lam) - vol_ball(d, Lam_min)) * R ** d
    return float(np.sqrt(np.log(K) + np.log(1 / pfa)))


# ------------------------------------------------------------------------------------------------ Fourier
def z_exact(w, lam):
    """z(λ) = Σ_w e^{2iπ⟨λ, w⟩} / √N, for λ of shape (..., d)."""
    lam = np.asarray(lam, float)
    shp = lam.shape[:-1]
    L = lam.reshape(-1, w.shape[1])
    out = np.empty(len(L), complex)
    chunk = max(1, int(2e7 // max(len(w), 1)))
    for i in range(0, len(L), chunk):
        out[i:i + chunk] = np.exp(1j * TWO_PI * (w @ L[i:i + chunk].T)).sum(0)
    return (out / np.sqrt(len(w))).reshape(shp)


class Grid:
    """z on the grid λ = h k, |λ_i| ≤ Lam, h = 1 / (q R) (q points per peak width)."""

    def __init__(self, w, R, Lam=LAM, q=3.0, chunk=256):
        n, d = w.shape
        h = 1.0 / (q * R)
        m = int(np.floor(Lam / h))
        ax = (np.arange(-m, m + 1) + 0.137) * h        # offset: lattice points do not fall on the grid
        M = len(ax)
        S = np.zeros(M ** d, complex)
        half = d // 2
        for c in range(0, n, chunk):
            E = [np.exp(1j * TWO_PI * np.outer(ax, w[c:c + chunk, j])) for j in range(d)]   # d × (M, n_c)
            A = E[0]
            for j in range(1, half):
                A = (A[:, None, :] * E[j][None, :, :]).reshape(-1, A.shape[1])
            Bm = E[half]
            for j in range(half + 1, d):
                Bm = (Bm[:, None, :] * E[j][None, :, :]).reshape(-1, Bm.shape[1])
            S += (A @ Bm.T).ravel()
        self.z = (S / np.sqrt(n)).reshape((M,) * d)
        self.ax, self.h, self.d, self.R = ax, h, d, R
        self.lam = np.stack(np.meshgrid(*([ax] * d), indexing="ij"), -1)   # (M, ..., M, d)
        self.r = np.linalg.norm(self.lam, axis=-1)

    def cells_to_K(self, mask):
        """Number of independent cells (of volume R^{-d}) in the zone, ×2 for the symmetry λ → −λ."""
        return float(2 * mask.sum() * self.h ** self.d * self.R ** self.d)


def local_max(F, mask, k):
    """Indices (multi-indices) of the k highest local maxima of F in the mask."""
    Fm = np.where(mask, F, -np.inf)
    mx = maximum_filter(Fm, size=3, mode="constant", cval=-np.inf)
    idx = np.nonzero((Fm == mx) & np.isfinite(Fm))
    vals = Fm[idx]
    o = np.argsort(-vals)[:k]
    return [tuple(i[o[t]] for i in idx) for t in range(len(o))]


def refine_peak(w, lam0, R, max_shift=1.0, iters=8):
    """Maximizes |S(λ)|² by Newton from lam0 (variable u = R (λ − lam0)). Returns (λ, z(λ))."""
    lam0 = np.asarray(lam0, float)
    d = len(lam0)
    c = 2j * np.pi / R
    u = np.zeros(d)
    best_u, best_f = u.copy(), None
    for _ in range(iters):
        e = np.exp(1j * TWO_PI * (w @ (lam0 + u / R)))
        S = e.sum()
        we = w * e[:, None]
        Si = c * we.sum(0)
        Sij = c * c * (we.T @ w)
        f = abs(S) ** 2
        g = 2.0 * np.real(np.conj(S) * Si)
        H = 2.0 * np.real(np.outer(np.conj(Si), Si) + np.conj(S) * Sij)
        if best_f is None or f > best_f:
            best_u, best_f = u.copy(), f
        ev = np.linalg.eigvalsh(H)
        step = -np.linalg.solve(H, g) if ev.max() < 0 else g / (np.linalg.norm(g) + 1e-300) * 0.1
        if np.linalg.norm(step) > 0.5:
            step *= 0.5 / np.linalg.norm(step)
        u = u + step
        if np.linalg.norm(step) < 1e-7:
            break
    if np.linalg.norm(best_u) > max_shift:
        best_u = np.zeros(d)
    lam = lam0 + best_u / R
    return lam, complex(z_exact(w, lam[None])[0])


# ------------------------------------------------------------------------------------------------ distance
def lattice_distance(BT, BL):
    """min over γ ∈ GL_d(Z) of ||B_T γ B_L^{-1} − I||_F (lattice distance), by rounding B_T^{-1} B_L on reduced bases,
    then local improvement (γ ± E_ij). Exact when T is close to L; returns inf if the rounding is not unimodular."""
    Tr, _ = lll(BT)
    Lr, _ = lll(BL)
    Li = np.linalg.inv(Lr)
    G = np.rint(np.linalg.solve(Tr, Lr))
    if abs(abs(np.linalg.det(G)) - 1) > 1e-6:
        return float("inf")
    d = BT.shape[1]
    I = np.eye(d)
    f = lambda G: float(np.linalg.norm(Tr @ G @ Li - I))
    best = f(G)
    improved = True
    while improved:
        improved = False
        for i in range(d):
            for j in range(d):
                for s in (-1, 1):
                    G2 = G.copy()
                    G2[i, j] += s
                    if abs(abs(np.linalg.det(G2)) - 1) < 1e-6:
                        v = f(G2)
                        if v < best - 1e-12:
                            best, G, improved = v, G2, True
    return best


# ------------------------------------------------------------------------------------------------ matching
def match_robust(w, T, R, cut=1.5, C=1.0):
    """One-point-per-site matching, with a dummy site at cost C per point (d-dimensional rule_match.match_robust).
    Returns (total cost, k of each point's site, site index or −1, sites P, coordinates K, nearest site)."""
    P, K = lattice_points(T, R + 2.0)
    tree = cKDTree(P)
    near = tree.query(w)[1]
    n = len(w)
    nb = tree.query_ball_point(w, cut)
    lens = np.fromiter((len(x) for x in nb), int, n)
    rows = np.r_[np.repeat(np.arange(n), lens), np.arange(n)]
    cols = np.r_[np.concatenate([np.asarray(x, int) for x in nb]) if lens.sum() else np.zeros(0, int),
                 len(P) + np.arange(n)]
    d2 = np.r_[((w[rows[:-n]] - P[cols[:-n]]) ** 2).sum(1) + 1e-12, np.full(n, C)]
    r, c = min_weight_full_bipartite_matching(csr_matrix((d2, (rows, cols)), shape=(n, len(P) + n)))
    col = np.empty(n, int)
    col[r] = c
    dummy = col >= len(P)
    site = np.where(dummy, -1, col)
    cost = float(((w[~dummy] - P[col[~dummy]]) ** 2).sum() + C * dummy.sum())
    kk = K[np.where(dummy, near, col)]
    return cost, kk, site, P, K, near


def polish(w, T, R, iters=3, C=1.0):
    """Refits the basis T on the whole cloud (ICP): one-point-per-site matching, then least squares
    T = (Σ w_i k_iᵀ)(Σ k_i k_iᵀ)^{-1} on the matched points (known origin: no translation).
    Fourier peaks give T to within ~1/R; with N points, the fit is much more precise.
    Returns (T, result of the last matching)."""
    d = T.shape[1]
    m = None
    for _ in range(iters):
        m = match_robust(w, T, R, C=C)
        cost, kk, site = m[0], m[1], m[2]
        ok = site >= 0
        if ok.sum() < 3 * d:
            break
        Kk, W = kk[ok], w[ok]
        G = Kk.T @ Kk
        if abs(np.linalg.det(G)) < 1e-9:
            break
        Tn = (W.T @ Kk) @ np.linalg.inv(G)
        if not np.all(np.isfinite(Tn)) or abs(np.linalg.det(Tn)) < 1e-6:
            break
        done = np.linalg.norm(Tn - T) < 1e-7
        T = Tn
        if done:
            break
    m = match_robust(w, T, R, C=C)
    return T, m


def em_anneal(w, T, R, a, factors=(3.0, 2.0, 1.4), steps=4, iters=12):
    """EM with deterministic annealing: first a fixed at 3, 2, then 1.4 times its value (smoother likelihood, wider
    basin of attraction), only T moves; then free EM. Returns like em_fit."""
    for fct in factors:
        T, _, _ = em_fit(w, T, R, fct * a, iters=steps, fix_a=True)
    return em_fit(w, T, R, a, iters=iters)


def em_fit(w, T, R, a, iters=12, tol=1e-6, rho_max=2.0, fix_a=False):
    """Maximum likelihood of the model w_i = T k_i + ξ_i (ξ ~ N(0, a/2 I), k_i a uniform latent site) by EM
    (latent-variable model; with q = the exact posterior, the ELBO bound is tight and this is EM).
      E step: r_ik ∝ exp(−|w_i − T k|² / a) over neighbouring sites (radius 3√a);
      M step: T maximizes −Σ r |w − T k|²/a + N log|det T| (the weight of a site is covol(T)/V), i.e.
                T G − A = (N a / 2) T^{-T} with G = Σ r k kᵀ, A = Σ r w kᵀ (fixed point); then a = (2/d) Σ r |w − T k|² / N.
                Without the log|det T| term, EM drifts toward denser lattices.
    The hard matching of polish() is its "k-means" version (hard assignment). Returns (T, a, log-likelihood
    per point) with ℓ/N = mean_i log Σ_k exp(−|w_i − T k|²/a) − (d/2) log(πa) + log covol(T) (up to a constant):
    the density of a point is the mean of Gaussians centered on the sites, with weight covol(T) per unit volume."""
    n, d = w.shape
    ll_old = -np.inf
    for it in range(iters + 1):
        rho = min(rho_max, max(1.0, 3.0 * np.sqrt(a)))
        P, K = lattice_points(T, R + rho)
        tree = cKDTree(P)
        nb = tree.query_ball_point(w, rho)
        lens = np.fromiter((len(x) for x in nb), int, n)
        if lens.sum() == 0:
            return T, a, -np.inf
        rows = np.repeat(np.arange(n), lens)
        idx = np.concatenate([np.asarray(x, int) for x in nb if len(x)])
        diff = w[rows] - P[idx]
        logit = -(diff ** 2).sum(1) / a
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, rows, logit)
        ex = np.exp(logit - mx[rows])
        s = np.bincount(rows, ex, n)
        has = lens > 0
        lse = np.where(has, mx + np.log(np.where(has, s, 1.0)), -1e3)       # point with no nearby site: very unlikely
        ll = float(lse.mean() - d / 2 * np.log(np.pi * a) + np.log(abs(np.linalg.det(T))))
        if it == iters or abs(ll - ll_old) < tol:
            return T, a, ll
        ll_old = ll
        r = ex / s[rows]
        Kk = K[idx]
        G = (Kk * r[:, None]).T @ Kk
        if abs(np.linalg.det(G)) < 1e-9:
            return T, a, ll
        A = (w[rows] * r[:, None]).T @ Kk
        Gi = np.linalg.inv(G)
        Tn = T.copy()
        for _ in range(30):                              # M step with the N log|det T| term (site weights):
            Tn2 = (A + 0.5 * n * a * np.linalg.inv(Tn).T) @ Gi    # T G − A = (N a / 2) T^{-T}, fixed point
            if np.linalg.norm(Tn2 - Tn) < 1e-12:
                Tn = Tn2
                break
            Tn = Tn2
        res = ((w[rows] - Kk @ Tn.T) ** 2).sum(1)
        an = float((2.0 / d) * (r * res).sum() / max(has.sum(), 1))
        if not np.all(np.isfinite(Tn)) or abs(np.linalg.det(Tn)) < 1e-6 or not np.isfinite(an) or an <= 1e-4:
            return T, a, ll
        T, a = Tn, (a if fix_a else an)
    return T, a, ll

