"""2D figure: recovery rate below R_c, original Fourier algorithm vs Fourier + neural verifier.

Reads results/ensemble/test.jsonl (6,400 test maps, 800 per value of R/R_c, scored by the 3-seed ensemble and, on the
same clouds, by the original algorithm) and results/ensemble/thresholds.json (threshold fixed on the calibration set
for a 1% wrong-answer target); nothing is recomputed.
Usage (from verifier-2d/): python3 make_figures.py   ->   ../docs/figures/verifier_2d.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 0.1
F = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def main():
    res = os.path.join(HERE, "results", "ensemble")
    recs = [json.loads(l) for l in open(os.path.join(res, "test.jsonl"))]
    THR_1PCT = json.load(open(os.path.join(res, "thresholds.json")))["0.01"]
    by = {f: [r for r in recs if abs(r["f"] - f) < 1e-9] for f in F}
    curves = [
        ("Ceiling: true lattice among the refined candidates", [np.mean([r["cover"] for r in by[f]]) for f in F],
         dict(color=INK2, ls="--", lw=1.8, marker="o", ms=4)),
        ("Original Fourier algorithm", [np.mean([r["base"] < EPS for r in by[f]]) for f in F],
         dict(color="#eb6834", lw=2.2, marker="o", ms=6, mec=SURF)),
        ("Fourier + refinement + verifier, always answers", [np.mean([r["d"] == 0 for r in by[f]]) for f in F],
         dict(color="#2a78d6", lw=2.2, marker="o", ms=6, mec=SURF)),
        ("Fourier + refinement + verifier, certified (≤ 1% wrong target)",
         [np.mean([r["Z"] >= THR_1PCT and r["d"] == 0 for r in by[f]]) for f in F],
         dict(color="#2a78d6", lw=2, ls=(0, (4, 2)), marker="s", ms=5)),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for name, ys, st in curves:
        ax.plot(F, ys, label=name, **st)
    wrong = np.mean([r["Z"] >= THR_1PCT and r["d"] != 0 for r in recs])
    ax.set_xticks(F)
    ax.set_xlabel("R / R_c  (radius relative to the critical radius)")
    ax.set_ylabel("% of maps where the lattice is recovered")
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color="#ecebe6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Dimension 2, below R_c ({len(recs)} test maps; certified answers wrong on {wrong:.1%} of maps)",
                 fontsize=12.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=10.5)
    out = os.path.join(HERE, "..", "docs", "figures", "verifier_2d.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("written", out)
    for name, ys, _ in curves:
        print(f"{name}: " + ", ".join(f"{y:.0%}" for y in ys) + f"  (mean {np.mean(ys):.1%})")


if __name__ == "__main__":
    main()
