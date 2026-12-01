"""Fourier baselines on a point cloud: the original peak rule, and the same rule with geometric constraints.

The verifier pipeline uses rules_on_cloud(w, R, B, methods=("base", ...)) to score the original algorithm on the
same clouds as the verifier (option --rules of verif_data.py). The rules use no learning.

Common chain: NUFFT map with step 1/(4R) on |λ| ≤ 1.6, argmax, Newton refinement on the exact sum,
no floor (two vectors are always returned; certification uses a threshold c on Z, swept):

  base     v1 = highest peak in the annulus 0.3 ≤ |λ| ≤ 1.6; v2 = highest peak not collinear with v1.
           K1 = K2 = annulus area × R². This is the original algorithm without the floor.
  geo      Constraints valid for ANY lattice, with the dual covolume estimated from the data, D = N / (πR²)
           (point density = 1 / covol(L) = covol(L*), relative error ~1%):
           - v1 is the shortest dual vector: |v1| ≤ sqrt(2D/√3) (Hermite constant in dimension 2);
           - (v1, v2) is a reduced basis: |v1 × v2| = D, and |<v1, v2>| ≤ min(|v1|², |v2|²) / 2.
           So, given v1, v2 lies in two thin bands (width 2/R) parallel to v1: K2 is of order R, not R².
  geo+λ₂   geo, plus the prior of the training distribution: λ₂(L*) ≤ 1.3, hence |v2| ≤ 1.3 and |v1| ≥ D / 1.3.
  geo-joint  geo, but v1 and v2 chosen jointly: 8 candidates for v1 (local maxima), best v2 in the band of
           each, keep the pair that maximizes (z1² − log K1) + (z2² − log K2).
  geo-phase  geo, but with the real part Re z instead of |z| (known origin: true peaks are real positive),
           score t² + log(2t√π) − log K (tail of Re z ~ N(0, 1/2) over K cells).

Certification statistic: Z = min(z1² − log K1, z2² − log K2), z = |S| / √N, K = area of the zone × R².
Success: d(T, L) < 0.1 (lattice distance). Test seeds 10^6 to 10^6 + 3999.

Usage: python3 rule_geo.py --n 4000 --workers 16 --out results/fourier_rules
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import M_grid, M_exact, refine_peak, gauss_reduce, dual_basis, lattice_distance  # noqa: E402
from nn_data import sample_params, point_cloud, LAM, LAM2_MAX  # noqa: E402
from run_mc import LAM_MIN  # noqa: E402

EPS = 0.1
METHODS = ("base", "geo", "geo+λ₂", "geo-joint", "geo-phase")
HERMITE = np.sqrt(2.0 / np.sqrt(3.0))


def pick(G, z, mask, w, R):
    """Highest peak of the map in the zone, refined on the exact sum. Returns (λ, z at the peak)."""
    if not mask.any():
        return None, -np.inf
    zz = np.where(mask, z, -np.inf)
    i, j = np.unravel_index(np.argmax(zz), zz.shape)
    lam, h = refine_peak(w, np.array([G.lx[i, j], G.ly[i, j]]), R)
    return lam, h * np.pi * R * R / np.sqrt(len(w))


def run_one(seed):
    import warnings
    warnings.filterwarnings("ignore")
    B, a, R, Rc = sample_params(seed, test=True)
    w = point_cloud(seed, B, R, a)
    out = {"seed": seed, "f": round(R / Rc, 1), "R": R, "a": a}
    out.update(rules_on_cloud(w, R, B))
    return out


def rules_on_cloud(w, R, B, methods=METHODS):
    """Applies the rules `methods` to the cloud w (window R); B is only used to measure d(T, L)."""
    N = len(w)
    G = M_grid(w, R, Lam=LAM, keep_complex=True)
    z = G.A * np.pi * R * R / np.sqrt(N)
    zre = np.real(G.C) * np.pi * R * R / np.sqrt(N)
    lx, ly = G.lx, G.ly
    r = np.sqrt(lx ** 2 + ly ** 2)
    cell = G.step ** 2
    ann = (r >= LAM_MIN) & (r <= LAM)
    D = N / (np.pi * R * R)
    tol = 1.0 / R                                    # half-width of the zones (≈ width of a peak)
    out = {"N": N, "D": D}

    def zone2(v1, m):
        n1 = np.linalg.norm(v1)
        cross = v1[0] * ly - v1[1] * lx                 # v1 × λ
        if m == "base":
            return ann & (np.abs(cross) > 0.1 * n1 * r)
        dot = v1[0] * lx + v1[1] * ly
        m2 = ann & (np.abs(np.abs(cross) - D) <= tol * n1) \
                 & (np.abs(dot) <= np.minimum(n1 ** 2, r ** 2) / 2 + tol * n1)
        if m == "geo+λ₂":
            m2 &= r <= LAM2_MAX + tol
        return m2

    for m in methods:
        if m == "geo-joint":
            # v1 and v2 chosen jointly: for the 8 best local maxima in the v1 zone, best v2 in its
            # band; keep the pair that maximizes (z1² − log K1) + (z2² − log K2). Certification: same Z (min).
            m1 = ann & (r <= np.sqrt(2 * D / np.sqrt(3)) + tol)
            K1 = m1.sum() * cell * R * R
            zz = np.where(m1, z, -np.inf)
            core = zz[1:-1, 1:-1]; ismax = np.isfinite(core)
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    if sx or sy:
                        ismax &= core >= zz[1 + sx:zz.shape[0] - 1 + sx, 1 + sy:zz.shape[1] - 1 + sy]
            ii, jj = np.nonzero(ismax); ii += 1; jj += 1
            top = np.argsort(-zz[ii, jj])[:8]
            best = None
            for t in top:
                v1, h = refine_peak(w, np.array([lx[ii[t], jj[t]], ly[ii[t], jj[t]]]), R)
                z1 = h * np.pi * R * R / np.sqrt(N)
                m2 = zone2(v1, m)
                v2, z2 = pick(G, z, m2, w, R)
                if v2 is None:
                    continue
                K2 = m2.sum() * cell * R * R
                S = z1 ** 2 - np.log(K1) + z2 ** 2 - np.log(K2)
                if best is None or S > best[0]:
                    best = (S, v1, z1, v2, z2, K2)
            _, v1, z1, v2, z2, K2 = best
            Z = min(z1 ** 2 - np.log(K1), z2 ** 2 - np.log(K2))
            Bs = gauss_reduce(np.stack([v1, v2], 1))
            if np.linalg.det(Bs) < 0:
                Bs = Bs[:, ::-1]
            d = lattice_distance(dual_basis(Bs), B)["d_F"]
            out[m] = {"Z": float(Z), "d": float(d), "logK1": float(np.log(K1)), "logK2": float(np.log(K2))}
            continue
        if m == "geo-phase":
            # Known origin (model W = {n + ξ_n}): E M_R(m) = φ(m) > 0 for m ∈ L*, the noise has a uniform phase.
            # Search for the maximum of Re z (not |z|), and certify with the Gaussian tail of Re z ~ N(0, 1/2):
            # K P(Re z > t) ≈ K e^{-t²} / (2 t √π), hence the score t² + log(2 t √π) − log K (same scale as z² − log K).
            def score(t, K):
                return t * t + np.log(2 * t * np.sqrt(np.pi)) - np.log(K) if t > 0 else -np.inf

            def pick_re(mask):
                if not mask.any():
                    return None, -np.inf
                zz = np.where(mask, zre, -np.inf)
                i, j = np.unravel_index(np.argmax(zz), zz.shape)
                lam, _ = refine_peak(w, np.array([lx[i, j], ly[i, j]]), R)
                t = float(np.real(M_exact(w, lam[None], R)[0])) * np.pi * R * R / np.sqrt(N)
                return lam, t
            m1 = ann & (r <= np.sqrt(2 * D / np.sqrt(3)) + tol)
            v1, t1 = pick_re(m1)
            m2 = zone2(v1, "geo")
            v2, t2 = pick_re(m2)
            K1, K2 = m1.sum() * cell * R * R, m2.sum() * cell * R * R
            Z = min(score(t1, K1), score(t2, K2)) if v2 is not None else -np.inf
            d = np.inf
            if v2 is not None and abs(v1[0] * v2[1] - v1[1] * v2[0]) > 1e-9:
                Bs = gauss_reduce(np.stack([v1, v2], 1))
                if np.linalg.det(Bs) < 0:
                    Bs = Bs[:, ::-1]
                d = lattice_distance(dual_basis(Bs), B)["d_F"]
            out[m] = {"Z": float(Z), "d": float(d), "logK1": float(np.log(K1)), "logK2": float(np.log(K2))}
            continue
        if m == "base":
            m1 = ann
        else:
            rmax = np.sqrt(2 * D / np.sqrt(3)) + tol
            rmin = max(LAM_MIN, D / LAM2_MAX - tol) if m == "geo+λ₂" else LAM_MIN
            m1 = ann & (r >= rmin) & (r <= rmax)
        v1, z1 = pick(G, z, m1, w, R)
        m2 = zone2(v1, m)
        v2, z2 = pick(G, z, m2, w, R)
        K1, K2 = m1.sum() * cell * R * R, m2.sum() * cell * R * R
        Z = min(z1 ** 2 - np.log(K1), z2 ** 2 - np.log(K2)) if v2 is not None else -np.inf
        d = np.inf
        if v2 is not None and abs(v1[0] * v2[1] - v1[1] * v2[0]) > 1e-9:
            Bs = gauss_reduce(np.stack([v1, v2], 1))
            if np.linalg.det(Bs) < 0:
                Bs = Bs[:, ::-1]
            d = lattice_distance(dual_basis(Bs), B)["d_F"]
        out[m] = {"Z": float(Z), "d": float(d), "logK1": float(np.log(K1)), "logK2": float(np.log(K2))}
    return out


def nn_curve(path):
    """Optional reference curve read from a markdown table: list of (logit threshold, right, wrong)."""
    pts = []
    for line in open(path):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 7 and c[0].lstrip("-").isdigit():
            pts.append((int(c[0]), float(c[1].rstrip("%")) / 100, float(c[2].rstrip("%")) / 100))
    # the file also contains the rule's table (threshold c): keep the first block (logits 0 to 12)
    seen, out = set(), []
    for p in pts:
        if p[0] in seen:
            break
        seen.add(p[0]); out.append(p)
    return out


def rates(recs, m, c):
    ok = np.mean([(r[m]["Z"] >= c) and (r[m]["d"] < EPS) for r in recs])
    bad = np.mean([(r[m]["Z"] >= c) and (r[m]["d"] >= EPS) for r in recs])
    return ok, bad, 1 - ok - bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/fourier_rules")
    ap.add_argument("--nn", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jl = os.path.join(args.out, "rule_geo.jsonl")
    t0 = time.time()
    seeds = [10 ** 6 + i for i in range(args.n)]
    recs = []
    with Pool(args.workers) as pool, open(jl, "w") as fh:
        for k, rec in enumerate(pool.imap_unordered(run_one, seeds, chunksize=4)):
            recs.append(rec); fh.write(json.dumps(rec) + "\n")
            if k % 500 == 0:
                print(f"  {k + 1}/{args.n}  ({time.time() - t0:.0f} s)", flush=True)
    print(f"done in {time.time() - t0:.0f} s")
    report(recs, args)


def report(recs, args):
    low = [r for r in recs if r["f"] <= 1.0]
    high = [r for r in recs if r["f"] > 1.0]
    cs = np.arange(-2, 14.5, 0.5)
    L = ["# Fourier rules with geometric constraints", "",
         f"Test set ({len(recs)} maps, seeds 10^6+), success = d(T, L) < 0.1. "
         "Below R_c = R/R_c ≤ 1.0; above = R/R_c > 1.0. Z = min(z1² − log K1, z2² − log K2), threshold c swept.", "",
         "## Size of the search zones (median log K, below R_c)", "",
         "| rule | log K1 (v1) | log K2 (v2) |", "|---|---|---|"]
    for m in METHODS:
        L.append(f"| {m} | {np.median([r[m]['logK1'] for r in low]):.2f} | {np.median([r[m]['logK2'] for r in low]):.2f} |")
    L += ["", "## Without certification (c = −∞): right / wrong", "", "| rule | below R_c | above |", "|---|---|---|"]
    for m in METHODS:
        a, b = (np.mean([r[m]["d"] < EPS for r in g]) for g in (low, high))
        L.append(f"| {m} | {a:.0%} / {1 - a:.0%} | {b:.0%} / {1 - b:.0%} |")
    L += ["", "## Sweep of the threshold c (below R_c: right / wrong; above: right / wrong)", "",
          "| c | " + " | ".join(f"{m} below R_c | {m} above" for m in METHODS) + " |",
          "|---|" + "---|" * (2 * len(METHODS))]
    curves = {m: [] for m in METHODS}
    for c in cs:
        row = []
        for m in METHODS:
            ok, bad, _ = rates(low, m, c); okh, badh, _ = rates(high, m, c)
            curves[m].append((c, ok, bad))
            row += [f"{ok:.0%} / {bad:.1%}", f"{okh:.0%} / {badh:.1%}"]
        if float(c).is_integer():
            L.append(f"| {c:g} | " + " | ".join(row) + " |")

    nn = nn_curve(args.nn) if os.path.exists(args.nn) else []
    L += ["", "## At a fixed rate of wrong lattices, below R_c: rate of right lattices", "",
          "| wrong ≤ | " + " | ".join(METHODS) + " | reference |", "|---|" + "---|" * (len(METHODS) + 1)]
    for target in (0.005, 0.01, 0.02, 0.05, 0.10):
        row = [max([ok for _, ok, bad in curves[m] if bad <= target] or [0]) for m in METHODS]
        row.append(max([ok for _, ok, bad in nn if bad <= target] or [0]))
        L.append(f"| {target:.1%} | " + " | ".join(f"{v:.0%}" for v in row) + " |")

    L += ["", "## By R/R_c, at the threshold giving ≤ 5% wrong lattices below R_c", "",
          "| R/R_c | " + " | ".join(f"{m}: right / wrong" for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    c5 = {m: min([c for c, ok, bad in curves[m] if bad <= 0.05] or [cs[-1]]) for m in METHODS}
    for f in sorted({r["f"] for r in recs}):
        g = [r for r in recs if r["f"] == f]
        L.append(f"| {f} | " + " | ".join("{:.0%} / {:.0%}".format(*rates(g, m, c5[m])[:2]) for m in METHODS) + " |")
    L.append("")
    L.append("Thresholds used: " + ", ".join(f"{m} c = {c5[m]:g}" for m in METHODS) + ".")
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "rule_geo.md"), "w").write(txt)
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
    import plotstyle as ps
    ps.setup()
    fig, ax = ps.new_fig(5.6, 4.0)
    cols = {"base": ps.CAT[3], "geo": ps.CAT[2], "geo+λ₂": ps.CAT[1], "geo-joint": ps.CAT[5], "geo-phase": ps.CAT[4]}
    labels = {"base": "threshold rule (no prior)", "geo": "rule + covolume constraint (from data)",
              "geo+λ₂": "rule + covolume + training prior λ₂ ≤ 1.3",
              "geo-joint": "rule + covolume, v1 and v2 chosen jointly",
              "geo-phase": "rule + covolume + phase (known origin)"}
    for m in METHODS:
        ax.plot([b for _, _, b in curves[m]], [o for _, o, _ in curves[m]], "o-", ms=3, color=cols[m], label=labels[m])
    if nn:
        ax.plot([b for _, _, b in nn], [o for _, o, _ in nn], "s-", ms=4, color=ps.CAT[0], label="neural network")
    ax.set_xlim(-0.005, 0.3)
    ax.set_xlabel("wrong-lattice rate below R_c"); ax.set_ylabel("right-lattice rate below R_c")
    ax.set_title("below R_c (R/R_c = 0.6 to 1.0)")
    h, l = ax.get_legend_handles_labels(); ps.legend_below(fig, h, l, ncol=1)
    fig.savefig(os.path.join(args.out, "rule_geo_vs_nn.png")); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        out = sys.argv[2] if len(sys.argv) > 2 else "results/fourier_rules"
        recs = [json.loads(l) for l in open(os.path.join(out, "rule_geo.jsonl"))]
        report(recs, argparse.Namespace(out=out, nn=""))
    else:
        main()
