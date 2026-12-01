"""Candidate lattices and their per-candidate features: Fourier proposes, a learned model chooses.

Below R_c, the true lattice is almost always among the ~70 candidates proposed by the
Fourier map. The hard part is not finding it but choosing it: each feature on its own (peak heights,
one-point-per-site matching cost) separates it only weakly from the wrong ones. Combining weak features to
approximate the likelihood ratio is a supervised learning problem.

For each map: the candidates of rule_match.py; for each candidate (reduced dual basis m, m') the features:
  - Fourier: Re z and |z| at m and m' (exact sum), Re z at m + m' and m − m' (third peak), geo-phase score;
  - real space: one-point-per-site matching cost (per point), and its gap to the best cost of the map;
  - context: log N.
No lattice-shape feature (so as not to relearn the distribution of test lattices). Label: d(T, L) < 0.1.
Standalone experiment (main): gradient-boosted trees (HistGradientBoosting) trained on maps with seeds distinct from the test.
Answer: the candidate with the highest probability; certification: that probability, threshold swept.

Usage: python3 rule_rank.py --out results/rank
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
sys.path.insert(0, HERE)
from lattice_fourier import M_grid, M_exact, refine_peak, gauss_reduce, dual_basis, lattice_distance  # noqa: E402
from nn_data2 import point_cloud, sample_params, LAM  # noqa: E402
from run_mc import LAM_MIN  # noqa: E402
from rule_match import match, local_max, K1, K2, EPS, best_at  # noqa: E402

FEATS = ("re1", "re2", "ab1", "ab2", "re_min", "re_pm", "geo_phase", "cost", "dcost", "logN", "re_min_rel")


def score(t, K):
    return t * t + np.log(2 * t * np.sqrt(np.pi)) - np.log(K) if t > 0 else -50.0


def candidates(w, R, use_phase=True):
    """Candidate lattices of the map (same construction as rule_match.py): list of {Bs, T, K1z, K2z}.
    use_phase=False searches peaks on |z| instead of Re z (unknown translation: the phase carries no information)."""
    N = len(w)
    G = M_grid(w, R, Lam=LAM, keep_complex=True)
    zre = (np.real(G.C) if use_phase else np.abs(G.C)) * np.pi * R * R / np.sqrt(N)
    lx, ly = G.lx, G.ly
    r = np.hypot(lx, ly)
    cell = G.step ** 2
    D, tol = N / (np.pi * R * R), 1.0 / R
    ann = (r >= LAM_MIN) & (r <= LAM)
    half = (lx > 0) | ((lx == 0) & (ly > 0))
    m1 = ann & half & (r <= np.sqrt(2 * D / np.sqrt(3)) + tol)
    K1z = 2 * m1.sum() * cell * R * R
    out = []
    for p, q in zip(*local_max(zre, m1, K1)):
        v1, _ = refine_peak(w, np.array([lx[p, q], ly[p, q]]), R)
        n1 = np.linalg.norm(v1)
        cross, dot = v1[0] * ly - v1[1] * lx, v1[0] * lx + v1[1] * ly
        m2 = ann & (np.abs(cross - D) <= tol * n1) & (np.abs(dot) <= np.minimum(n1 ** 2, r ** 2) / 2 + tol * n1)
        K2z = 2 * m2.sum() * cell * R * R
        for s, t in zip(*local_max(zre, m2, K2)):
            v2, _ = refine_peak(w, np.array([lx[s, t], ly[s, t]]), R)
            if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 0.1 * n1 * np.linalg.norm(v2):
                continue
            Bs = gauss_reduce(np.stack([v1, v2], 1))
            if np.linalg.det(Bs) < 0:
                Bs = Bs[:, ::-1]
            out.append({"Bs": Bs, "T": dual_basis(Bs), "K1z": K1z, "K2z": K2z})
    return out


def fourier_features(w, R, c):
    """Fourier features of a candidate: Re z and |z| at the two peaks of its reduced basis, third peak, geo-phase score."""
    m, mp = c["Bs"][:, 0], c["Bs"][:, 1]
    z = M_exact(w, np.stack([m, mp, m + mp, m - mp]), R) * np.pi * R * R / np.sqrt(len(w))
    return {"re1": z[0].real, "re2": z[1].real, "ab1": abs(z[0]), "ab2": abs(z[1]),
            "re_min": min(z[0].real, z[1].real), "re_pm": max(z[2].real, z[3].real),
            "geo_phase": min(score(z[0].real, c["K1z"]), score(z[1].real, c["K2z"])), "logN": np.log(len(w))}


def add_relative(rows):
    """Features relative to the map: gap to the best cost, and to the best minimal height."""
    if rows:
        cmin = min(x["cost"] for x in rows); rmax = max(x["re_min"] for x in rows)
        for x in rows:
            x["dcost"] = x["cost"] - cmin
            x["re_min_rel"] = x["re_min"] - rmax


def run_one(seed):
    import warnings
    warnings.filterwarnings("ignore")
    B, a, R, Rc, _ = sample_params(seed, test=True, covol=(1.0, 1.0))
    f = round(R / Rc, 1)
    if f > 1.0:
        return None
    w = point_cloud(seed, B, R, a)
    N = len(w)
    rows = []
    for c in candidates(w, R):
        x = fourier_features(w, R, c)
        x["cost"] = match(w, c["T"], R)[0] / N
        x["y"] = lattice_distance(c["T"], B)["d_F"] < EPS
        rows.append(x)
    add_relative(rows)
    return {"seed": seed, "f": f, "rows": rows}


def collect(seeds, workers):
    out = []
    with Pool(workers) as pool:
        for k, rec in enumerate(pool.imap_unordered(run_one, seeds, chunksize=4)):
            if rec is not None:
                out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rank")
    ap.add_argument("--ref", required=True, help="per-map reference results (.jsonl) on the same seeds")
    ap.add_argument("--ntrain", type=int, default=8000, help="training seeds (about half fall below R_c)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    test_seeds = [10 ** 6 + i for i in range(4000)]                 # same test seeds as the verifier
    train_seeds = [3 * 10 ** 6 + i for i in range(args.ntrain)]     # distinct seeds
    test = collect(test_seeds, args.workers)
    train = collect(train_seeds, args.workers)
    print(f"candidates computed in {time.time() - t0:.0f} s: {len(train)} training maps, {len(test)} test maps")

    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr = np.array([[x[k] for k in FEATS] for m in train for x in m["rows"]])
    ytr = np.array([x["y"] for m in train for x in m["rows"]])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    clf.fit(Xtr, ytr)

    ref = {r["seed"]: r for r in map(json.loads, open(args.ref))}
    recs = []
    for m in test:
        rr = ref[m["seed"]]
        rec = {"seed": m["seed"], "f": m["f"], "geo-phase": rr["geo-phase"], "net": rr["net"]}
        if m["rows"]:
            X = np.array([[x[k] for k in FEATS] for x in m["rows"]])
            p = clf.predict_proba(X)[:, 1]
            i = int(np.argmax(p))
            rec["learned"] = {"Z": float(p[i]), "d": 0.0 if m["rows"][i]["y"] else 1.0}
            j = int(np.argmin([x["cost"] for x in m["rows"]]))
            rec["match"] = {"Z": 0.0, "d": 0.0 if m["rows"][j]["y"] else 1.0}
            rec["cover"] = bool(any(x["y"] for x in m["rows"]))
        else:
            rec["learned"] = rec["match"] = {"Z": -np.inf, "d": 1.0}
            rec["cover"] = False
        recs.append(rec)
    with open(os.path.join(args.out, "rank.jsonl"), "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    M = ("geo-phase", "net", "learned")
    L = ["# Learned ranking of candidate lattices (Fourier proposes, a learned model chooses)", "",
         f"Test: {len(recs)} maps below R_c (covolume 1). Training: "
         f"{len(train)} maps below R_c with distinct seeds, {len(Xtr)} candidates. Success = d(T, L) < 0.1.", "",
         "## Rate of right lattices below R_c, at a fixed rate of wrong lattices", "",
         "| wrong ≤ | geo-phase | reference | learned ranking |", "|---|---|---|---|"]
    for t in (0.005, 0.01, 0.02, 0.05, 0.10, 1.0):
        L.append(f"| {'no certification' if t == 1.0 else f'{t:.1%}'} | " + " | ".join(f"{best_at(recs, m, t):.0%}" for m in M) + " |")
    L += ["", "## By R/R_c, no certification: right lattice", "",
          "| R/R_c | n | geo-phase | reference | matching only | learned ranking | coverage (ceiling) |",
          "|---|---|---|---|---|---|---|"]
    for f in sorted({r["f"] for r in recs}):
        g = [r for r in recs if r["f"] == f]
        L.append(f"| {f} | {len(g)} | " + " | ".join(f"{np.mean([x[m]['d'] < EPS for x in g]):.0%}" for m in ("geo-phase", "net", "match", "learned"))
                 + f" | {np.mean([x['cover'] for x in g]):.0%} |")
    imp = getattr(clf, "feature_importances_", None)
    L += ["", f"Total coverage (the true lattice is among the candidates): {np.mean([r['cover'] for r in recs]):.1%}. "
          "This is the ceiling of any method that chooses among these candidates."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "rank.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
