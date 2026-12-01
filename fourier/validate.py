"""Checks of the computation chain (run before any simulation):
 1. the NUFFT reproduces the direct sum M_R(lambda) on the grid (relative error ~1e-6);
 2. away from L^*, N |M_R|^2 follows an Exp(1) law and the max over the annulus is ~ sqrt(log K / N);
 3. the lattice distance is 0 for two bases of the same lattice, and matches the
    worked examples (shear s -> |s|, rotation theta -> theta sqrt 2);
 4. the full estimator recovers Z^2 in an easy case (a = 0.1, R = 60).
"""
import time
import numpy as np
from lattice_fourier import (simulate, M_exact, M_grid, noise_stats, lattice_distance, dual_points_in_disc,
                             gauss_reduce, dual_basis, estimate, LATTICES, phi)

rng = np.random.default_rng(1)

# 1. NUFFT contre somme directe
R, a = 40.0, 0.3
w = simulate(LATTICES["Z2"], R, a, rng)
t = time.time(); G = M_grid(w, R, Lam=1.5, oversample=4.0); t_grid = time.time() - t
i = rng.integers(0, 2 * G.kmax + 1, size=(300, 2))
lam = np.stack([G.lx[i[:, 0], i[:, 1]], G.ly[i[:, 0], i[:, 1]]], 1)
exact = np.abs(M_exact(w, lam, R))
approx = G.A[i[:, 0], i[:, 1]]
err = np.abs(approx - exact)
print(f"[1] NUFFT: N={len(w)}, grid {G.A.shape}, {t_grid:.1f} s; "
      f"max error |M| = {err.max():.2e} (values from 0 to {exact.max():.3f}), "
      f"relative error vs N^(-1/2) = {err.max() * np.sqrt(len(w)):.1e}")
assert err.max() < 1e-4 / np.sqrt(len(w)) * 10

# 2. noise model
Lam, Lam_min = 1.5, 0.3
Bs = gauss_reduce(dual_basis(LATTICES["Z2"]))
true_peaks = dual_points_in_disc(Bs, 1.8)
r2 = G.lx ** 2 + G.ly ** 2
mask = (r2 >= Lam_min ** 2) & (r2 <= Lam ** 2)
for p in true_peaks:
    mask &= ((G.lx - p[0]) ** 2 + (G.ly - p[1]) ** 2) > (2.0 / R) ** 2
# independent cells: subsample the grid at step 1/R (grid at step 1/(4R))
sub = np.zeros_like(mask); sub[::4, ::4] = True
v = G.A[mask & sub] ** 2 * len(w)
rms, nmax, ncells = noise_stats(G, true_peaks, Lam, Lam_min)
K = np.pi * (Lam ** 2 - Lam_min ** 2) * R ** 2
print(f"[2] noise: N|M|^2 over {len(v)} cells: mean {v.mean():.3f} (Exp(1) -> 1), "
      f"P(>1)={np.mean(v > 1):.3f} (->0.368), P(>3)={np.mean(v > 3):.3f} (->0.050); "
      f"rms/N^-1/2 = {rms * np.sqrt(len(w)):.3f}; max/N^-1/2 = {nmax * np.sqrt(len(w)):.2f} "
      f"vs sqrt(log K)={np.sqrt(np.log(K)):.2f} (K={K:.0f})")

# 3. lattice distance
I = np.eye(2)
C = np.array([[1.0, 1.0], [0.0, 1.0]])
print(f"[3] distance: same lattice, other basis: d_F = {lattice_distance(C, I)['d_F']:.2e}")
for s in (0.1, 0.02):
    S = np.array([[1.0, s], [0.0, 1.0]])
    r = lattice_distance(S, I)
    print(f"    shear s={s}: d_F={r['d_F']:.4f}, d_log={r['d_log']:.4f} (expected {s})")
th = 0.1
Rt = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
r = lattice_distance(Rt @ C, I)
print(f"    rotation theta=0.1 (non-reduced basis): d_F={r['d_F']:.4f}, d_log={r['d_log']:.4f} (expected {th*np.sqrt(2):.4f})")
D = np.diag([1.01, 1 / 1.01]) @ np.array([[1.0, 3.0], [0.0, 1.0]])
r = lattice_distance(D, I)
print(f"    stretch 1.01 (non-reduced basis): d_F={r['d_F']:.4f} (expected {np.sqrt(2)*0.01:.4f})")
# duality: d(T*, L*) = d(T, L)
r1 = lattice_distance(Rt @ C, LATTICES["yakir"]); r2_ = lattice_distance(dual_basis(Rt @ C), dual_basis(LATTICES["yakir"]))
print(f"    duality: d_log(T,L)={r1['d_log']:.4f}, d_log(T*,L*)={r2_['d_log']:.4f}")

# 4. estimateur complet, cas facile
for name in ("Z2", "yakir"):
    B = LATTICES[name]
    w = simulate(B, 60.0, 0.1, rng)
    t = time.time(); res = estimate(w, 60.0, B); dt = time.time() - t
    print(f"[4] {name}, a=0.1, R=60: N={res.N}, threshold={res.threshold:.4f}, max noise={res.noise_max:.4f}, "
          f"true peaks={np.round(res.peaks_true_height, 4).tolist()} (phi={np.round(phi(gauss_reduce(dual_basis(B)).T, 0.1), 4).tolist()}), "
          f"{len(res.detected)} peaks detected, d_F={res.d_F:.2e}, d_log={res.d_log:.2e}, d_F without refinement={res.d_F_grid:.2e}, "
          f"covolume error={res.scale:.1e} ({dt:.1f} s)")
    print("    estimated dual basis:", np.round(dual_basis(res.B_T), 4).tolist() if res.B_T is not None else None,
          " true:", np.round(gauss_reduce(dual_basis(B)), 4).tolist())
