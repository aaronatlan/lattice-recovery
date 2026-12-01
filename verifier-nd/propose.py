"""Candidate lattices, reference rules and per-candidate features, in dimension d.

Generalizes rule_rank.candidates and rule_geo (2D):
- **original algorithm** ("base"): v_1 = highest peak of |z| in the annulus, then v_j = highest peak outside
  the span of v_1, ..., v_{j−1} (distance > 0.1 |λ|), refined by Newton;
- **candidates** ("Fourier proposes"): a choice tree over the local maxima of Re z (the phase, known origin) or of |z|.
  Step 1: the K_1 highest peaks under the Hermite bound |v_1| ≤ √γ_d D^{1/d} (D = N / V_d R^d, covolume of the dual).
  Intermediate steps: the K_j highest peaks independent of the previous ones, size-reduced
  (|⟨λ, v_i⟩| ≤ min(|v_i|², |λ|²)/2) and under the Minkowski bound Π|v_i| · |λ|^{d−j+1} ≤ γ_d^{d/2} D.
  Last step: the K_d highest peaks in the slab |det(v_1, ..., v_{d−1}, λ)| = D (thickness ~ 1/R), size-
  reduced. In d = 2 this is exactly the 2D construction (Hermite disc, then covolume band);
- **geo-phase rule**: the first branch of the tree (the highest peak at each step), certified by
  Z = min_j score(Re z_j, K_j) as in 2D;
- candidates that describe the same lattice (different bases) are **merged**: otherwise the true lattice
  appears several times and the verifier's probability is split. The number of copies becomes a feature.
"""
import numpy as np
from scipy.ndimage import maximum_filter

import latd
from latd import LAM, LAM_MIN, HERMITE

GEN = np.random.default_rng(12345).normal(size=8)        # generic direction for the half-space λ ~ −λ
Q_GRID = {2: 4.0, 3: 3.0, 4: 2.5}
K_TREE = {2: (12, 6), 3: (8, 6, 4), 4: (8, 5, 4, 3)}


def score(t, K):
    """Gaussian tail of Re z ~ N(0, 1/2) at level t, corrected for the number of cells K (like rule_rank.score)."""
    return t * t + np.log(2 * t * np.sqrt(np.pi)) - np.log(K) if t > 0 else -50.0


class Field:
    """The map z on the grid, its local maxima in the annulus, and a sample of the annulus to estimate
    the volume of the search zones."""

    def __init__(self, w, R, d, use_phase=True, rng_seed=0):
        self.w, self.R, self.d, self.N = w, R, d, len(w)
        self.G = latd.Grid(w, R, q=Q_GRID.get(d, 2.5))
        self.F = np.real(self.G.z) if use_phase else np.abs(self.G.z)
        ann = (self.G.r >= LAM_MIN) & (self.G.r <= LAM)
        Fm = np.where(ann, self.F, -np.inf)
        mx = maximum_filter(Fm, size=3, mode="constant", cval=-np.inf)
        idx = np.nonzero((Fm == mx) & np.isfinite(Fm))
        o = np.argsort(-Fm[idx])
        self.pk_lam = self.G.lam[idx][o]                 # local maxima, from highest to lowest
        self.pk_val = Fm[idx][o]
        lam_ann = self.G.lam[ann]
        sub = np.random.default_rng(rng_seed).choice(len(lam_ann), size=min(40000, len(lam_ann)), replace=False)
        self.mc = lam_ann[sub]                           # uniform sample of the annulus
        self.vol_ann = latd.vol_ball(d, LAM) - latd.vol_ball(d, LAM_MIN)
        self.D = self.N / latd.vol_ball(d, R)            # covolume of the dual, read from the density
        self.tol = 1.0 / R
        self.e = GEN[:d] / np.linalg.norm(GEN[:d])

    def K_of(self, keep_mc):
        """Number of independent cells of a zone (×2: the zone is a half-space or a single slab)."""
        return 2.0 * self.vol_ann * float(np.mean(keep_mc)) * self.R ** self.d + 1e-9


POST_TOL = 0.02    # merging after EM: lattice distance below which two refitted lattices are "the same"
                   # (the 1/R tolerance of raw peaks would absorb true lattices into nearby wrong ones)
RED = 0.5          # size reduction: |⟨λ, v_i⟩| ≤ RED · min(|v_i|², |λ|²); 0.5 = reduced basis (as in 2D)


def zone(F, lam, V, last, red=None):
    """Mask of the admissible λ (n × d array) after the already chosen vectors V (list), for the next step."""
    d, D, tol = F.d, F.D, F.tol
    r = np.linalg.norm(lam, axis=1)
    ok = (r >= LAM_MIN) & (r <= LAM)
    j = len(V)                                           # number of vectors already chosen
    if j == 0:
        return ok & (lam @ F.e > 0) & (r <= np.sqrt(HERMITE[d]) * D ** (1 / d) + tol)
    Vm = np.array(V)
    for v in V:                                          # size reduction
        nv = v @ v
        ok &= np.abs(lam @ v) <= (RED if red is None else red) * np.minimum(nv, r ** 2) + tol * np.sqrt(nv)
    Qm, _ = np.linalg.qr(Vm.T)                           # orthonormal basis of span(V)
    perp = lam - (lam @ Qm) @ Qm.T
    dist = np.linalg.norm(perp, axis=1)
    if last:                                             # covolume slab
        vol = np.sqrt(abs(np.linalg.det(Vm @ Vm.T)))
        h = D / vol
        nrm = np.linalg.svd(Vm, full_matrices=True)[2][-1]          # normal to span(V)
        return ok & (np.abs(lam @ nrm - h) <= tol + 0.02 * h)
    bound = (HERMITE[d] ** (d / 2) * D / np.prod(np.linalg.norm(Vm, axis=1))) ** (1 / (d - j)) + tol
    return ok & (dist > 0.1 * r) & (r <= bound) & (lam @ F.e > 0)


def grid_values(F, X):
    """Value of the map (Re z or |z|) at the grid point nearest to each x (NaN outside the annulus)."""
    G = F.G
    idx = np.rint((X - G.ax[0]) / G.h).astype(int)
    r = np.linalg.norm(X, axis=1)
    ok = np.all((idx >= 0) & (idx < len(G.ax)), axis=1) & (r >= LAM_MIN) & (r <= LAM)
    out = np.full(len(X), np.nan)
    out[ok] = F.F[tuple(idx[ok].T)]
    return out


def pooled(F, lam, V, a_hat, cmax=2):
    """Pooled score of a candidate λ: if λ completes the already chosen vectors V well, all the points λ + Σ c_i v_i
    (|c_i| ≤ cmax) are peaks of the dual lattice. The map is summed over these points, weighted by the expected height
    φ(x) = exp(−π² â |x|²), and normalized so that the noise keeps a fixed variance (matched filter)."""
    j = len(V)
    g = np.arange(-cmax, cmax + 1)
    C = np.stack(np.meshgrid(*([g] * j), indexing="ij"), -1).reshape(-1, j)
    M = C @ np.array(V)                                  # offsets in the already chosen sublattice
    X = lam[:, None, :] + M[None, :, :]                  # (n, m, d)
    vals = grid_values(F, X.reshape(-1, F.d)).reshape(X.shape[:2])
    wts = np.exp(-np.pi ** 2 * a_hat * (X ** 2).sum(-1))
    wts = np.where(np.isnan(vals), 0.0, wts)
    return np.nansum(wts * np.nan_to_num(vals), 1) / np.sqrt((wts ** 2).sum(1) + 1e-12)


def tree(F, K=None, pool_top=60):
    """Choice tree: list of (refined dual vectors, Re z or |z| values at the peaks, K of the zones).
    Step 1: the K_1 highest local maxima. Next steps: among the pool_top highest maxima of the zone, the
    K_j best by pooled score, which also counts the peaks λ + Σ c_i v_i."""
    d = F.d
    K = K or K_TREE[d]
    out = []
    if not hasattr(F, "a_hat"):                          # noise estimated from the highest peak: z ≈ √N φ(v)
        lam1, z1 = latd.refine_peak(F.w, F.pk_lam[0], F.R)
        phi1 = min(max(abs(z1) / np.sqrt(F.N), 1e-3), 0.99)
        F.a_hat = float(np.clip(-np.log(phi1) / (np.pi ** 2 * (lam1 @ lam1)), 0.02, 1.0))

    def rec(V, vals, Ks):
        j = len(V)
        if j == d:
            out.append((np.array(V), np.array(vals), np.array(Ks)))
            return
        last = j == d - 1
        keep = zone(F, F.pk_lam, V, last)
        Kz = F.K_of(zone(F, F.mc, V, last))
        pk = F.pk_lam[keep]
        if j:
            pk = pk[:pool_top]
            if len(pk):
                pk = pk[np.argsort(-pooled(F, pk, V, F.a_hat))]
        for lam0 in pk[:K[j]]:
            lam, zc = latd.refine_peak(F.w, lam0, F.R)
            if j and np.linalg.matrix_rank(np.array(V + [lam]), tol=1e-6) < j + 1:
                continue
            rec(V + [lam], vals + [zc], Ks + [Kz])
    rec([], [], [])
    return out


def same_lattice(Bs1, Bs2, tol):
    """Same dual lattice, up to peak position errors: Bs2 = Bs1 γ + E, γ ∈ GL_d(Z), columns of E ≤ tol."""
    G = np.rint(np.linalg.solve(Bs1, Bs2))
    if abs(abs(np.linalg.det(G)) - 1) > 1e-6:
        return False
    return float(np.linalg.norm(Bs1 @ G - Bs2, axis=0).max()) <= tol


def candidates(F, K=None, merge_tol=None, refine="em"):
    """Distinct candidates: reduced dual basis Bs, lattice basis T, Fourier features, number of copies."""
    cands = []
    tol = merge_tol or 1.0 / F.R                         # same peaks, to within a peak width
    for V0, zs0, Ks in tree(F, K):
        Bs0, _ = latd.lll(V0.T)
        if abs(np.linalg.det(Bs0)) < 1e-9:
            continue
        ll, a_em, m = np.nan, np.nan, None
        if refine == "em":                               # maximum likelihood by EM, from the candidate
            T, a_em, ll = latd.em_fit(F.w, latd.dual_basis(Bs0), F.R, F.a_hat)
        elif refine == "icp":                            # hard version (k-means): matching + least squares
            T, m = latd.polish(F.w, latd.dual_basis(Bs0), F.R)
        else:
            T = latd.dual_basis(Bs0)
        if refine in ("em", "icp"):
            Bs, _ = latd.lll(latd.dual_basis(T))
            T = latd.dual_basis(Bs)
        else:
            Bs = Bs0
        V = Bs.T
        zs = latd.z_exact(F.w, V) if refine in ("em", "icp") else zs0
        re = np.real(zs)
        geo = min(score(t, k) for t, k in zip(re, Ks))
        c = {"Bs": Bs, "T": T, "V": V, "z": zs, "geo": geo, "copies": 1, "match": m, "ll": ll, "a_em": a_em,
             "minima": latd.successive_minima(Bs)}       # basis-independent: used to spot duplicates
        dup = None
        for i, o in enumerate(cands):                    # same lattice, another basis?
            if refine in ("em", "icp"):                  # refitted lattices: precise, only merge near-equal ones
                same = np.max(np.abs(o["minima"] - c["minima"])) < 0.05 and latd.lattice_distance(o["T"], T) < POST_TOL
            else:                                        # raw peaks: same peaks to within a peak width
                same = np.max(np.abs(o["minima"] - c["minima"])) < 2 * tol and same_lattice(o["Bs"], Bs, tol)
            if same:
                dup = i
                break
        if dup is None:
            cands.append(c)
        else:
            cands[dup]["copies"] += 1
            better = (ll > cands[dup]["ll"]) if refine == "em" else (geo > cands[dup]["geo"])
            if better:                                   # keep the best version
                c["copies"] = cands[dup]["copies"]
                cands[dup] = c
    return cands


def candidates_beam(F, K, n_em=150, merge_tol=None):
    """Beam search: a wide tree (many leaves), ranked by the Fourier score over the whole
    dual lattice (leading term of the likelihood, cheap), then EM only on the n_em best leaves.
    In d = 4, the true lattice was mostly lost at the intermediate vector (step 3, a zone without strong constraints)."""
    tol = merge_tol or 1.0 / F.R
    leaves = []
    for V0, zs0, Ks in tree(F, K):
        Bs0, _ = latd.lll(V0.T)
        if abs(np.linalg.det(Bs0)) < 1e-9:
            continue
        mins = latd.successive_minima(Bs0)
        dup = None
        for i, o in enumerate(leaves):                   # same peaks (exact duplicates): a single leaf
            if np.max(np.abs(o[3] - mins)) < 1e-6 and same_lattice(o[0], Bs0, 1e-6):
                dup = i
                break
        if dup is not None:
            leaves[dup][4] += 1
            continue
        leaves.append([Bs0, zs0, Ks, mins, 1, lattice_fourier_score(F, Bs0, F.a_hat)])
    leaves.sort(key=lambda x: -np.nan_to_num(x[5], nan=-1e9))
    cands = []
    for Bs0, zs0, Ks, mins0, cp, lfs0 in leaves[:n_em]:
        T, a_em, ll = latd.em_fit(F.w, latd.dual_basis(Bs0), F.R, F.a_hat)
        Bs, _ = latd.lll(latd.dual_basis(T))
        T = latd.dual_basis(Bs)
        V = Bs.T
        zs = latd.z_exact(F.w, V)
        geo = min(score(t, k) for t, k in zip(np.real(zs), Ks))
        c = {"Bs": Bs, "T": T, "V": V, "z": zs, "geo": geo, "copies": cp, "match": None, "ll": ll, "a_em": a_em,
             "minima": latd.successive_minima(Bs)}
        dup = None
        for i, o in enumerate(cands):                    # after EM: only merge near-equal lattices
            if np.max(np.abs(o["minima"] - c["minima"])) < 0.05 and latd.lattice_distance(o["T"], T) < POST_TOL:
                dup = i
                break
        if dup is None:
            cands.append(c)
        else:
            cands[dup]["copies"] += cp
            if ll > cands[dup]["ll"]:
                c["copies"] = cands[dup]["copies"]
                cands[dup] = c
    return cands


def base_rule(F):
    """Original algorithm in dimension d: highest independent peaks of |z|, no covolume constraint."""
    G, w, R, d = F.G, F.w, F.R, F.d
    A = np.abs(G.z)
    ann = (G.r >= LAM_MIN) & (G.r <= LAM)
    lam_all, val_all = G.lam[ann], A[ann]
    o = np.argsort(-val_all)
    lam_all, val_all = lam_all[o], val_all[o]
    Kann = float(ann.sum() * G.h ** d * R ** d)
    V, zs = [], []
    for j in range(d):
        if j == 0:
            lam0 = lam_all[0]
        else:
            Qm, _ = np.linalg.qr(np.array(V).T)
            perp = lam_all - (lam_all @ Qm) @ Qm.T
            ok = np.linalg.norm(perp, axis=1) > 0.1 * np.linalg.norm(lam_all, axis=1)
            if not ok.any():
                return None, -np.inf
            lam0 = lam_all[np.argmax(ok)]
        lam, zc = latd.refine_peak(w, lam0, R)
        V.append(lam)
        zs.append(abs(zc))
    Bs = np.array(V).T
    if abs(np.linalg.det(Bs)) < 1e-9:
        return None, -np.inf
    Z = min(z * z - np.log(Kann) for z in zs)
    return latd.dual_basis(latd.lll(Bs)[0]), float(Z)


FEATS = ("re_min", "re_mean", "ab_min", "ab_mean", "pair_min", "pair_mean", "geo", "cost", "dcost",
         "reassigned", "dummy", "copies", "logN", "re_min_rel", "ll", "dll", "a_ratio")
FEATS2 = FEATS + ("occ0", "occ1", "occ2p", "lfs", "lfs_rel")      # extra features (option --extra)


def occupancy(w, T, R):
    """Occupancy of the interior sites (|n| ≤ R − 1) when each point goes to its nearest site: fractions of sites
    with 0, 1 and ≥ 2 points. If the lattice is right, almost every site has exactly one point."""
    from scipy.spatial import cKDTree
    P, _ = latd.lattice_points(T, R + 1.0)
    near = cKDTree(P).query(w)[1]
    cnt = np.bincount(near, minlength=len(P))[np.linalg.norm(P, axis=1) <= R - 1.0]
    if len(cnt) == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(cnt == 0)), float(np.mean(cnt == 1)), float(np.mean(cnt >= 2))


def lattice_fourier_score(F, Bs, a):
    """Sum of Re z over all points m of the candidate dual lattice in the annulus (one per pair ±m), weighted by
    φ(m) = exp(−π² a |m|²) and normalized: the first-order term of the log-likelihood (Poisson summation). For the true
    lattice, each term is √N φ(m) on average; the noise keeps a fixed variance."""
    V, nV = latd.short_vectors(Bs)
    keep = (nV >= LAM_MIN) & (nV <= LAM) & (V @ F.e > 0)
    M, nM = V[keep], nV[keep]
    if len(M) == 0:
        return np.nan
    zm = np.real(latd.z_exact(F.w, M))
    ph = np.exp(-np.pi ** 2 * a * nM ** 2)
    return float((ph * zm).sum() / np.sqrt((ph ** 2).sum()))


def features(F, cands, extra=False):
    """Features of each candidate, independent of d (except through their values)."""
    w, R, N, d = F.w, F.R, F.N, F.d
    rows = []
    for c in cands:
        V = c["V"]
        re, ab = np.real(c["z"]), np.abs(c["z"])
        pairs = [(V[i] + V[j], V[i] - V[j]) for i in range(d) for j in range(i + 1, d)]
        zp = np.real(latd.z_exact(w, np.array([p for pr in pairs for p in pr]))).reshape(-1, 2).max(1)
        cost, kk, site, P, K, near = c["match"] if c.get("match") is not None else latd.match_robust(w, c["T"], R)
        rows.append({"re_min": re.min(), "re_mean": re.mean(), "ab_min": ab.min(), "ab_mean": ab.mean(),
                     "pair_min": zp.min(), "pair_mean": zp.mean(), "geo": c["geo"], "cost": cost / N,
                     "reassigned": float(np.mean(site != near)), "dummy": float(np.mean(site < 0)),
                     "copies": float(c["copies"]), "logN": float(np.log(N)),
                     "ll": float(c.get("ll", np.nan)), "a_ratio": float(c.get("a_em", np.nan) / F.a_hat)})
        if extra:
            a_c = c.get("a_em", np.nan)
            a_c = a_c if np.isfinite(a_c) else F.a_hat
            rows[-1]["occ0"], rows[-1]["occ1"], rows[-1]["occ2p"] = occupancy(w, c["T"], R)
            rows[-1]["lfs"] = lattice_fourier_score(F, c["Bs"], a_c)
    if rows:
        cmin = min(r["cost"] for r in rows)
        rmax = max(r["re_min"] for r in rows)
        lmax = np.nanmax([r["ll"] for r in rows]) if np.isfinite([r["ll"] for r in rows]).any() else np.nan
        fmax = np.nanmax([r.get("lfs", np.nan) for r in rows]) if extra else np.nan
        for r in rows:
            r["dcost"] = r["cost"] - cmin
            r["re_min_rel"] = r["re_min"] - rmax
            r["dll"] = r["ll"] - lmax
            if extra:
                r["lfs_rel"] = r["lfs"] - fmax
    return rows
