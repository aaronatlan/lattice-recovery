"""Checks of latd.py: in d = 2 against the validated 2D code, then consistency and run time in d = 3 and 4.

Usage: python3 test_latd.py
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, os.path.join(HERE, "..", "verifier-2d"))
import latd  # noqa: E402
import lattice_fourier as lf  # noqa: E402
from nn_data2 import R_crit as R_crit_2d  # noqa: E402
from rule_match import match_robust as match_2d  # noqa: E402

rng = np.random.default_rng(0)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name} {info}")


# --- d = 2 against the existing code
errs_rc, errs_d, errs_peak, errs_match = [], [], [], []
for t in range(20):
    B = lf.random_lattice(rng, lam2_max=1.3)
    a = rng.uniform(0.15, 0.28) / latd.successive_minima(latd.dual_basis(B))[-1] ** 2
    errs_rc.append(abs(latd.R_crit(B, a) / R_crit_2d(a, B) - 1))
    E = rng.normal(scale=0.03, size=(2, 2))
    T = (np.eye(2) + E) @ B @ np.array([[1, 1], [0, 1]])          # same lattice, changed basis, small perturbation
    errs_d.append(abs(latd.lattice_distance(T, B) - lf.lattice_distance(T, B)["d_F"]))
    R = 12.0
    w = lf.simulate(B, R, a, rng)
    m = latd.dual_basis(B)[:, 0] + rng.normal(scale=0.2 / R, size=2)
    l1, _ = latd.refine_peak(w, m, R)
    l2, _ = lf.refine_peak(w, m, R)
    errs_peak.append(np.linalg.norm(l1 - l2) * R)
    errs_match.append(abs(latd.match_robust(w, T, R)[0] / match_2d(w, T, R)[0] - 1))
check("R_c (d=2) = nn_data2.R_crit", max(errs_rc) < 2e-3, f"(max relative gap {max(errs_rc):.1e})")
check("distance (d=2) = lattice_fourier.lattice_distance", max(errs_d) < 1e-9, f"(max gap {max(errs_d):.1e})")
check("Newton (d=2) = lattice_fourier.refine_peak", max(errs_peak) < 1e-6, f"(max gap {max(errs_peak):.1e} × 1/R)")
check("matching (d=2) = rule_match.match_robust", max(errs_match) < 1e-9, f"(max relative gap {max(errs_match):.1e})")

# --- d = 2, 3, 4: internal consistency and timing
for d, R, q in ((2, 12.0, 4.0), (3, 8.0, 3.0), (4, 5.0, 2.5)):
    B = latd.random_lattice(rng, d)
    lam = latd.successive_minima(latd.dual_basis(B))
    check(f"d={d} covolume 1 and λ(L*) in the window", abs(abs(np.linalg.det(B)) - 1) < 1e-9 and lam[-1] <= 1.3,
          f"λ = {np.round(lam, 3)}")
    a = 0.2 / lam[-1] ** 2
    w = latd.simulate(B, R, a, np.random.default_rng(1))
    N = len(w)
    check(f"d={d} N ≈ V_d R^d", abs(N / latd.vol_ball(d, R) - 1) < 0.15, f"(N = {N}, V_d R^d = {latd.vol_ball(d, R):.0f})")
    t0 = time.time()
    G = latd.Grid(w, R, q=q)
    tg = time.time() - t0
    idx = tuple(rng.integers(0, len(G.ax), size=d))
    zg = G.z[idx]
    ze = latd.z_exact(w, G.lam[idx][None])[0]
    check(f"d={d} grid = exact sum", abs(zg - ze) < 1e-8, f"(grid {G.z.shape}, {tg:.1f} s)")
    # the weakest true peak of the dual basis, refined
    Bd, _ = latd.lll(latd.dual_basis(B))
    for j in range(d):
        lj, zj = latd.refine_peak(w, Bd[:, j], R)
    Rc = latd.R_crit(B, a)
    check(f"d={d} R_c finite", np.isfinite(Rc), f"(R_c = {Rc:.2f}, floor {latd.noise_floor(R, d):.2f}, "
          f"expected peak {np.sqrt(N) * np.exp(-np.pi ** 2 * a * lam[-1] ** 2):.2f}, last refined peak |z| = {abs(zj):.2f})")
    T = latd.lll(B @ np.eye(d))[0]
    t0 = time.time()
    c = latd.match_robust(w, T, R)
    check(f"d={d} matching of the true lattice", c[0] / N < 2 * a, f"(cost/pt {c[0] / N:.3f}, a = {a:.3f}, "
          f"{time.time() - t0:.2f} s)")
    check(f"d={d} distance(L, L) = 0", latd.lattice_distance(B @ np.eye(d), B) < 1e-9)
print("ALL GOOD" if ok else "SOME CHECKS FAILED")
