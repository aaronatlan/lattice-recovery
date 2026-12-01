"""Lattice sampling with random covolume, point clouds and complex Fourier maps.

Used by the verifier pipeline for sample_params (covolume range, optional noise range `aeff`) and point_cloud.
The complex map z = S / √N is kept: per pixel of the 64 × 64 image, the complex value of the cell where |z| is
largest. Channels: |z|, Re z, Im z. In the model of the paper (W = {n + ξ_n}, known origin), a true peak is
real positive on average while the noise floor has a uniform phase.
The point density D = N / (πR²) equals the covolume of the dual and is stored as an explicit channel;
the covolume of L can be random (log-uniform on [COVOL_MIN, COVOL_MAX]) so that D has to be read, not assumed,
and so that out-of-distribution covolumes can be tested.
R_c is recomputed for any covolume: peak e^{-π² a λ₂²} and number of points N = πR² / covol.

Stored channels (float16): |z|, Re z, Im z, z_thr (constant), D (constant).

Usage:
  python3 nn_data2.py --n 60000 --out data2/train.npz --workers 16
  python3 nn_data2.py --n 4000 --out data2/test_iid.npz --workers 16 --test --covol 1 1        # covolume 1
  python3 nn_data2.py --n 4000 --out data2/test_covol.npz --workers 16 --test                  # random covolume
  python3 nn_data2.py --n 4000 --out data2/test_ood.npz --workers 16 --test --covol 1.6 2.5    # out of distribution
"""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import simulate, M_grid, random_lattice, noise_threshold  # noqa: E402
from run_mc import lam2, LAM_MIN, PFA  # noqa: E402
from nn_data import LAM, SIZE, LAM2_MAX, AEFF_MIN, AEFF_MAX, F_MIN, F_MAX, F_TEST, PIX, target_map  # noqa: E402

COVOL_MIN, COVOL_MAX = 0.6, 1.6
CHANNELS = ("abs_z", "re_z", "im_z", "z_thr", "density")


def R_crit(a, B):
    """R_c for any covolume: π R² e^{-2π² a λ₂²} / covol = log K + log(1/pfa), K = annulus area × R²."""
    covol = abs(np.linalg.det(B))
    peak2 = np.exp(-2 * np.pi ** 2 * a * lam2(B) ** 2)
    Rs = np.geomspace(2, 5000, 6000)
    lhs = np.pi * Rs ** 2 * peak2 / covol
    rhs = np.log(np.pi * (LAM ** 2 - LAM_MIN ** 2) * Rs ** 2) + np.log(1 / PFA)
    i = np.argmax(lhs >= rhs)
    return float(Rs[i]) if lhs[-1] >= rhs[-1] else float("inf")


def sample_params(seed, test=False, covol=(COVOL_MIN, COVOL_MAX), aeff=None):
    """(B_L, a, R, R_c, covol) for a seed, deterministically. λ₂(L*) ≤ LAM2_MAX whatever the covolume.
    aeff = (min, max) replaces the range of a·λ₂² (out-of-distribution tests); same draw otherwise."""
    rng = np.random.default_rng([seed, zlib.crc32(b"nn2-params") % 100000])
    c = float(np.exp(rng.uniform(np.log(covol[0]), np.log(covol[1])))) if covol[1] > covol[0] else float(covol[0])
    s = np.sqrt(c)
    B = s * random_lattice(rng, lam2_max=LAM2_MAX * s)     # dual: vectors divided by s
    l2 = lam2(B)
    lo, hi = aeff if aeff is not None else (AEFF_MIN, AEFF_MAX)
    a = rng.uniform(lo, hi) / l2 ** 2
    Rc = R_crit(a, B)
    f = F_TEST[seed % len(F_TEST)] if test else rng.uniform(F_MIN, F_MAX)
    return B, float(a), float(f * Rc), float(Rc), c


def point_cloud(seed, B, R, a):
    rng = np.random.default_rng([seed, zlib.crc32(b"nn2-cloud") % 100000])
    return simulate(B, R, a, rng)


def pooled_maps(w, R):
    """SIZE × SIZE image: per pixel, the complex value of z at the cell of largest |z|. Returns (|z|, Re, Im, z_thr)."""
    G = M_grid(w, R, Lam=LAM, keep_complex=True)
    N = len(w)
    zc = G.C * (np.pi * R * R) / np.sqrt(N)
    zc[(G.lx ** 2 + G.ly ** 2) < LAM_MIN ** 2] = 0.0
    ix = np.clip(((G.lx + LAM) / PIX).astype(int), 0, SIZE - 1).ravel()
    iy = np.clip(((G.ly + LAM) / PIX).astype(int), 0, SIZE - 1).ravel()
    p = ix * SIZE + iy
    zc = zc.ravel(); az = np.abs(zc)
    o = np.lexsort((az, p))                       # sorted by pixel, then increasing |z|
    ps = p[o]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]   # cell of largest |z| in each pixel
    img = np.zeros(SIZE * SIZE, complex)
    img[ps[last]] = zc[o[last]]
    img = img.reshape(SIZE, SIZE)
    z_thr = noise_threshold(N, R, LAM, LAM_MIN, PFA) * (np.pi * R * R) / np.sqrt(N)
    return np.abs(img), img.real, img.imag, float(z_thr)


def make_sample(job):
    import warnings
    warnings.filterwarnings("ignore")
    seed, test, covol = job
    B, a, R, Rc, c = sample_params(seed, test, covol)
    w = point_cloud(seed, B, R, a)
    az, re, im, z_thr = pooled_maps(w, R)
    D = len(w) / (np.pi * R * R)
    x = np.stack([az, re, im, np.full_like(az, z_thr), np.full_like(az, D)], 0).astype(np.float16)
    tgt, _ = target_map(B)
    meta = np.array([seed, a, R, Rc, len(w), z_thr, lam2(B), c, D], np.float64)
    return x, tgt.astype(np.uint8), meta, B.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data2/train.npz")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="R/R_c on the F_TEST grid (seeds from 10^6)")
    ap.add_argument("--covol", type=float, nargs=2, default=(COVOL_MIN, COVOL_MAX), help="range of the covolume of L")
    ap.add_argument("--seed0", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seed0 = args.seed0 if args.seed0 is not None else (10 ** 6 if args.test else 0)
    jobs = [(seed0 + i, args.test, tuple(args.covol)) for i in range(args.n)]
    t0 = time.time()
    X, Y, M, BL = [], [], [], []
    with Pool(args.workers) as pool:
        for k, (x, y, m, b) in enumerate(pool.imap(make_sample, jobs, chunksize=8)):
            X.append(x); Y.append(y); M.append(m); BL.append(b)
            if k % 2000 == 0:
                print(f"  {k + 1}/{args.n}  ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(args.out, x=np.stack(X), y=np.stack(Y), meta=np.stack(M), B_L=np.stack(BL),
                        channels=np.array(CHANNELS), covol=np.array(args.covol), test=np.array(args.test),
                        meta_cols=np.array(["seed", "a", "R", "Rc", "N", "z_thr", "lambda2", "covol", "D"]))
    print(f"written {args.out}: {len(X)} samples in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
