"""Evaluation of the verifier ensemble: threshold fixed on calibration, results on the test set.

- **Ensemble**: average of the probabilities of the seeds.
- **Decision** (decision.py): answer with the most probable candidate; its confidence is the total probability of the
  candidates within d_F < 0.1 of it.
- **Threshold**: the lowest one whose rate of wrong answers (answer given and wrong, over all maps) is at most 1% (or
  5%) **on calibration**, then applied unchanged to the test set. Calibration covers the whole range 0.3 to 1 R_c:
  in practice R/R_c is unknown, so the threshold cannot depend on it.
- **Uncertainty**: bootstrap that resamples calibration (threshold re-estimated) and test together, 5-95% interval.
  The standard error of the test set alone would ignore the variability of the threshold.
- **Results per value of R/R_c**, and pooled over 0.4 to 1 (main result), 0.3 to 1 and 0.6 to 1. An average hides
  the failures of a sub-population.

Outputs in --out: results.md, thresholds.json, and test.jsonl with one line per test map:
{"seed", "f" = R/R_c, "N", "cover" (true lattice among the candidates), "Z" (confidence), "d" (0 if right),
 "base" (lattice distance of the original Fourier algorithm, if --baseline is given)}.

Usage: python3 evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz \
          --test data/test.npz --baseline results/baseline/test.jsonl --out results/ensemble
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from decision import Neighbors, confidence, threshold_for  # noqa: E402

TARGETS = (0.01, 0.05)
SPANS = (("0.4 to 1 R_c (main)", 0.4, 1.0), ("0.3 to 1 R_c", 0.3, 1.0), ("0.6 to 1 R_c", 0.6, 1.0))


def load(path):
    d = np.load(path)
    return {k: d[k] for k in ("y", "off", "meta", "T")}


def probs(runs, name):
    P = [np.load(os.path.join(r, f"probs_{name}.npz"))["p"] for r in runs]
    return np.mean(P, 0), P


def summarize(ct, okt, c, f, lo, hi):
    s = (f >= lo - 1e-9) & (f <= hi + 1e-9)
    a = ct >= c
    return float(np.mean((a & okt)[s])), float(np.mean((a & ~okt)[s]))


def boot(cc, okc, ct, okt, f, target, lo, hi, nboot, rng):
    J, F = [], []
    it = np.nonzero((f >= lo - 1e-9) & (f <= hi + 1e-9))[0]
    for _ in range(nboot):
        jc = rng.integers(0, len(cc), len(cc))
        c = threshold_for(cc[jc], okc[jc], target)
        jt = it[rng.integers(0, len(it), len(it))]
        a = ct[jt] >= c
        J.append(np.mean(a & okt[jt])); F.append(np.mean(a & ~okt[jt]))
    return np.percentile(J, [5, 95]), np.percentile(F, [5, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--baseline", default=None, help="baseline.py output on the same test maps")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    cal, tst = load(args.calib), load(args.test)
    cname, tname = (os.path.splitext(os.path.basename(p))[0] for p in (args.calib, args.test))
    pc_c, per_c = probs(args.runs, cname)
    pc_t, per_t = probs(args.runs, tname)
    f_t = np.round(tst["meta"][:, 1], 1)
    cover = np.array([tst["y"][int(tst["off"][i]):int(tst["off"][i + 1])].any() for i in range(len(f_t))])
    ncand = np.diff(tst["off"])
    nb_c, nb_t = Neighbors(cal), Neighbors(tst)
    cc, okc = confidence(pc_c, cal, nb_c)
    ct, okt = confidence(pc_t, tst, nb_t)
    thr = {t: threshold_for(cc, okc, t) for t in TARGETS}

    L = ["# Neural verifier, R/R_c from 0.3 to 1", "",
         f"Ensemble of {len(args.runs)} seeds. Calibration: {len(okc)} maps; test: {len(okt)} maps (fresh seeds). "
         "Right = d(T, L) < 0.1. Threshold chosen on calibration (whole range 0.3 to 1 R_c), applied to the test set. "
         "Intervals: 5-95% bootstrap over calibration and test together.", "",
         "## Results", "", "| range | target | right | wrong | right (5-95%) | wrong (5-95%) |", "|---|---|---|---|---|---|"]
    for name, lo, hi in SPANS:
        for t in TARGETS:
            j, fa = summarize(ct, okt, thr[t], f_t, lo, hi)
            bj, bf = boot(cc, okc, ct, okt, f_t, t, lo, hi, args.nboot, rng)
            L.append(f"| {name} | ≤ {t:.0%} wrong | {j:.1%} | {fa:.1%} | {bj[0]:.1%} to {bj[1]:.1%} | "
                     f"{bf[0]:.1%} to {bf[1]:.1%} |")
    base = None
    if args.baseline:
        bd = {r["seed"]: r["d"] for r in map(json.loads, open(args.baseline))}
        base = np.array([bd[int(s)] for s in tst["meta"][:, 0]])
    c = thr[0.01]
    a = ct >= c
    L += ["", "## Per value of R/R_c (threshold for ≤ 1% wrong)", "",
          "| R/R_c | maps | median N | median candidates | coverage | original algorithm | always answers | right | "
          "wrong | abstains |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(set(f_t)):
        s = f_t == v
        b = f"{np.mean(base[s] < 0.1):.1%}" if base is not None else "n/a"
        L.append(f"| {v} | {int(s.sum())} | {np.median(tst['meta'][s, 2]):.0f} | {np.median(ncand[s]):.0f} | "
                 f"{cover[s].mean():.1%} | {b} | {okt[s].mean():.1%} | {np.mean((a & okt)[s]):.1%} | "
                 f"{np.mean((a & ~okt)[s]):.1%} | {np.mean(~a[s]):.1%} |")
    L += ["", "## Each seed alone (threshold for ≤ 1% wrong, 0.4 to 1 R_c)", "", "| seed | right | wrong |", "|---|---|---|"]
    for r, pc1, pt1 in zip(args.runs, per_c, per_t):
        a1, b1 = confidence(pc1, cal, nb_c)
        a2, b2 = confidence(pt1, tst, nb_t)
        j, fa = summarize(a2, b2, threshold_for(a1, b1, 0.01), f_t, 0.4, 1.0)
        L.append(f"| {os.path.basename(r)} | {j:.1%} | {fa:.1%} |")
    L += ["", "## Calibration on the test set: stated confidence against observed accuracy", "",
          "| confidence | maps | stated | observed |", "|---|---|---|---|"]
    for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, .97), (.97, 1.01)):
        s = (ct >= lo) & (ct < hi)
        if s.any():
            L.append(f"| [{lo:.2f}, {min(hi, 1):.2f}) | {int(s.sum())} | {ct[s].mean():.3f} | {okt[s].mean():.3f} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "results.md"), "w").write(txt)
    json.dump({f"{t:.2f}": v for t, v in thr.items()}, open(os.path.join(args.out, "thresholds.json"), "w"), indent=1)
    with open(os.path.join(args.out, "test.jsonl"), "w") as fh:
        for i in range(len(f_t)):
            r = {"seed": int(tst["meta"][i, 0]), "f": float(f_t[i]), "N": int(tst["meta"][i, 2]), "cover": bool(cover[i]),
                 "Z": float(ct[i]), "d": 0.0 if okt[i] else 1.0}
            if base is not None:
                r["base"] = float(base[i])
            fh.write(json.dumps(r) + "\n")
    print(txt)


if __name__ == "__main__":
    main()
