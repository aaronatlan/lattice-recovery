"""Monte Carlo study of the original sequential Fourier algorithm (lattice_fourier.estimate): three studies.

  A  : Z², a = 0.1 to 0.4 in steps of 0.05 (and 0.5), grid of R around the predicted crossing radius
       (weakest peak = noise floor), 100 runs per point (60 for a >= 0.35, 20 for 0.5),
       plus R = 50, 100, 200 (30 runs) for the accuracy law.
  C1 : other lattices (rectangular diag(1/t, t), hexagonal, a second test lattice) at a = 0.1 and 0.2,
       25 runs per point; the R grid is centered on the predicted radius for a_eff = a·λ₂².
  C2 : 200 random (Haar) lattices, a = 0.1, R = 40, 100, 250, one noise draw per lattice.

Results as JSONL in results/ (resumable). Usage: python3 run_mc.py [A|C1|C2|all] [--workers 3]
"""
import argparse, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np
from lattice_fourier import (simulate, estimate, LATTICES, random_lattice, noise_threshold,
                             gauss_reduce, dual_basis)

LAM_MIN, PFA = 0.3, 0.05


def lam2(B):
    Bs = gauss_reduce(dual_basis(B))
    return float(np.sqrt((Bs ** 2).sum(0)).max())


def Lam_for(B):
    return max(1.6, round(lam2(B) + 0.3, 2))


def R_cross(a, B):
    """Radius where the weakest peak e^{-pi^2 a lambda_2^2} equals the noise floor."""
    l2 = lam2(B); Lam = Lam_for(B)
    Rs = np.geomspace(4, 5000, 4000)
    thr = noise_threshold(np.pi * Rs ** 2, Rs, Lam, LAM_MIN, PFA)
    peak = np.exp(-np.pi ** 2 * a * l2 ** 2)
    i = np.argmax(peak > thr)
    return float(Rs[i]) if peak > thr[-1] else float("inf")


FACTORS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.6, 1.8, 2.2, 3.0]


def grid(Rc, factors=FACTORS, Rmax=600):
    if Rc < 12:                                       # small a: the whole grid is within a few units
        return [8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30]
    return sorted({int(round(Rc * f)) for f in factors if Rc * f <= Rmax})


def plan_A():
    jobs = []
    for a in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
        n = 100 if a < 0.35 else 60
        Rs = grid(R_cross(a, LATTICES["Z2"]))
        for R in Rs:
            jobs += [("A", "Z2", a, R, s) for s in range(n)]
        for R in (50, 100, 200):                      # beyond the threshold: accuracy law
            if R > max(Rs):
                jobs += [("A", "Z2", a, R, s) for s in range(30)]
    for R in (256, 320, 384, 464):
        jobs += [("A", "Z2", 0.5, R, s) for s in range(20)]
    return jobs


def plan_C1():
    jobs = []
    for name in ("rect1.25", "rect1.5", "rect1.75", "rect2", "hex", "yakir"):
        for a in (0.1, 0.2):
            Rc = R_cross(a, LATTICES[name])
            if Rc * 1.3 > 600:
                continue                              # out of reach (predicted R > 450)
            fac = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.6, 1.8] + ([2.2] if Rc < 100 else [])
            for R in grid(Rc, factors=fac):
                jobs += [("C1", name, a, R, s) for s in range(25)]
    return jobs


def plan_C2():
    return [("C2", "random", 0.1, R, s) for s in range(200) for R in (40, 100, 250)]


def one(job):
    study, name, a, R, seed = job
    if name == "random":
        B = random_lattice(np.random.default_rng([seed, 2026]))
    else:
        B = LATTICES[name]
    # deterministic seed: zlib.crc32 is stable across runs (Python's hash(str) is not)
    rng = np.random.default_rng([seed, int(round(a * 1000)), int(R), zlib.crc32(name.encode()) % 100000])
    t0 = time.time()
    w = simulate(B, float(R), a, rng)
    Lam = 2.7 if name == "random" else Lam_for(B)
    res = estimate(w, float(R), B, Lam=Lam, Lam_min=LAM_MIN, pfa=PFA)
    return {
        "study": study, "lattice": name, "a": a, "R": R, "seed": seed, "N": res.N, "Lam": Lam,
        "lambda2": lam2(B), "B_L": B.tolist(),
        "threshold": res.threshold, "noise_rms": res.noise_rms, "noise_max": res.noise_max, "n_cells": res.n_cells,
        "peaks_true": res.peaks_true_height, "peaks_true_grid": res.peaks_true_height_grid,
        "n_detected": len(res.detected), "detected": res.detected,
        "v1": res.v1, "tau1": res.tau1, "v2": res.v2, "tau2": res.tau2,
        "success_basis": res.success_basis,
        "d_F": res.d_F, "d_log": res.d_log, "d_F_SL": res.d_F_SL, "d_F_grid": res.d_F_grid, "scale": res.scale,
        "B_T": res.B_T.tolist() if res.B_T is not None else None, "time": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="*", default=["all"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    studies = ["A", "C1", "C2"] if "all" in args.studies else args.studies
    for st in studies:
        path = f"results/{st}.jsonl"
        done = set()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line); done.add((r["lattice"], r["a"], r["R"], r["seed"]))
        jobs = [j for j in {"A": plan_A, "C1": plan_C1, "C2": plan_C2}[st]() if (j[1], j[2], j[3], j[4]) not in done]
        jobs.sort(key=lambda j: -j[3])
        print(f"{st}: {len(jobs)} runs to do ({len(done)} already done)", flush=True)
        t0 = time.time()
        with Pool(args.workers) as pool, open(path, "a") as f:
            for k, out in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
                f.write(json.dumps(out) + "\n"); f.flush()
                if k % 50 == 0:
                    print(f"  {k + 1}/{len(jobs)} {out['lattice']} a={out['a']} R={out['R']} d_F={out['d_F']:.1e} "
                          f"({out['time']:.1f} s, total {time.time() - t0:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
