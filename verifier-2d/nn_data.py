"""Sampling of lattices, noise levels and radii, and simulated Fourier maps with ground truth.

One sample = a random lattice L (Haar measure, randomly rotated, lambda_2(L*) <= LAM2_MAX), a noise level a
such that a·lambda_2² is uniform in [AEFF_MIN, AEFF_MAX], a radius R = f·R_c with f uniform in [F_MIN, F_MAX]
(training) or on a fixed grid (test). W ∩ B_R is simulated and the map |M_R| is computed on the fine grid of
lattice_fourier (step 1/(4R)), then max-pooled to a fixed SIZE x SIZE image on [-LAM, LAM]²,
in noise units (z = |S| / sqrt N, so the noise is ~1 and a peak is ~sqrt N phi). The origin (|lambda| < LAM_MIN)
is masked.

The verifier pipeline only uses sample_params, point_cloud and the constants below; everything is
reproducible from the seed.


Usage:
  python3 nn_data.py --n 30000 --out data/train.npz --workers 16
  python3 nn_data.py --n 4000  --out data/test.npz  --workers 16 --test     # f on the F_TEST grid, 400 per value
"""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np

SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fourier")
sys.path.insert(0, SIM)
from lattice_fourier import simulate, M_grid, random_lattice, gauss_reduce, dual_basis, dual_points_in_disc, noise_threshold  # noqa: E402
from run_mc import R_cross, lam2, LAM_MIN, PFA  # noqa: E402

LAM, SIZE = 1.6, 64                 # image: [-LAM, LAM]² in SIZE x SIZE pixels (pixel = 0.05)
LAM2_MAX = 1.3                      # lattices whose two basis peaks are inside the window with margin
AEFF_MIN, AEFF_MAX = 0.15, 0.28     # a·lambda_2²; R_c ranges from about 7.5 to 30 (below that, too few points)
F_MIN, F_MAX = 0.5, 1.6             # R / R_c in training
F_TEST = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
TOL = 0.06                          # one pixel around each dual point is positive
PIX = 2 * LAM / SIZE


def sample_params(seed, test=False):
    """(B_L, a, R, R_c) for a seed, deterministically."""
    rng = np.random.default_rng([seed, zlib.crc32(b"nn-params") % 100000])
    B = random_lattice(rng, lam2_max=LAM2_MAX)
    l2 = lam2(B)
    a = rng.uniform(AEFF_MIN, AEFF_MAX) / l2 ** 2
    Rc = R_cross(a, B)
    f = F_TEST[seed % len(F_TEST)] if test else rng.uniform(F_MIN, F_MAX)
    return B, float(a), float(f * Rc), float(Rc)


def point_cloud(seed, B, R, a):
    rng = np.random.default_rng([seed, zlib.crc32(b"nn-cloud") % 100000])
    return simulate(B, R, a, rng)


def pooled_zmap(w, R):
    """Map z = |S| / sqrt N max-pooled onto the fixed SIZE x SIZE image, origin masked. Returns (image, z_thr)."""
    G = M_grid(w, R, Lam=LAM)
    N = len(w)
    z = G.A * (np.pi * R * R) / np.sqrt(N)
    z[(G.lx ** 2 + G.ly ** 2) < LAM_MIN ** 2] = 0.0
    ix = np.clip(((G.lx + LAM) / PIX).astype(int), 0, SIZE - 1)
    iy = np.clip(((G.ly + LAM) / PIX).astype(int), 0, SIZE - 1)
    img = np.zeros((SIZE, SIZE), np.float32)
    np.maximum.at(img, (ix.ravel(), iy.ravel()), z.ravel().astype(np.float32))
    z_thr = noise_threshold(N, R, LAM, LAM_MIN, PFA) * (np.pi * R * R) / np.sqrt(N)
    return img, float(z_thr)


def target_map(B):
    """Binary image of the dual points (origin excluded) in the window, tolerance TOL."""
    pts = dual_points_in_disc(gauss_reduce(dual_basis(B)), LAM + 2 * TOL)
    c = (np.arange(SIZE) + 0.5) * PIX - LAM
    cx, cy = np.meshgrid(c, c, indexing="ij")
    tgt = np.zeros((SIZE, SIZE), np.float32)
    for p in pts:
        tgt[((cx - p[0]) ** 2 + (cy - p[1]) ** 2) <= TOL ** 2] = 1.0
    return tgt, pts


def make_sample(job):
    seed, test = job
    B, a, R, Rc = sample_params(seed, test)
    w = point_cloud(seed, B, R, a)
    img, z_thr = pooled_zmap(w, R)
    tgt, _ = target_map(B)
    x = np.stack([img, np.full_like(img, z_thr)], 0)          # 2 x SIZE x SIZE
    meta = np.array([seed, a, R, Rc, len(w), z_thr, lam2(B)], np.float64)
    return x, tgt, meta, B.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data/train.npz")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="R/R_c on the F_TEST grid (seeds from 10^6)")
    ap.add_argument("--seed0", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seed0 = args.seed0 if args.seed0 is not None else (10 ** 6 if args.test else 0)
    jobs = [(seed0 + i, args.test) for i in range(args.n)]
    t0 = time.time()
    X, Y, M, BL = [], [], [], []
    with Pool(args.workers) as pool:
        for k, (x, y, m, b) in enumerate(pool.imap(make_sample, jobs, chunksize=8)):
            X.append(x); Y.append(y); M.append(m); BL.append(b)
            if k % 500 == 0:
                print(f"  {k + 1}/{args.n}  ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(args.out, x=np.stack(X), y=np.stack(Y), meta=np.stack(M), B_L=np.stack(BL),
                        meta_cols=np.array(["seed", "a", "R", "Rc", "N", "z_thr", "lambda2"]))
    print(f"written {args.out}: {len(X)} samples in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
