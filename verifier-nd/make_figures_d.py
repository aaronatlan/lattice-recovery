"""Comparison across dimensions: d = 2, 3, 4 at equal signal-to-floor ratio ρ = (R/R_c)^{d/2}.

Reads the per-map results of rank_d.py (results/d*/rank.jsonl); nothing is recomputed.
Usage (from verifier-nd/): python3 make_figures_d.py   ->   ../docs/figures/dims_comparison.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {2: "results/d2", 3: "results/d3", 4: "results/d4"}
RHO = (0.6, 0.7, 0.8, 0.9, 1.0)
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
COL = {"learned": "#2a78d6", "base": "#eb6834"}
NAME = {"base": "Original algorithm", "learned": "Learned verifier, always answers",
        "cert": "Learned verifier, certified (≤ 1% wrong target)", "cover": "Ceiling: true lattice in the list"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def load(p):
    return [json.loads(l) for l in open(os.path.join(HERE, p, "rank.jsonl"))]


def rate(recs, key, rho, cert=False):
    g = [r for r in recs if abs(r["f"] - rho) < 1e-9]
    if key == "cover":
        return np.mean([r["cover"] for r in g])
    if cert:
        return np.mean([r["cert2"]["Z"] >= r["cert2"]["thr1"] and r["cert2"]["d"] == 0 for r in g])
    return np.mean([r[key]["d"] == 0 for r in g])


def main():
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    summary = {}
    for ax, (d, p) in zip(axs, RUNS.items()):
        recs = load(p)
        ax.plot(RHO, [rate(recs, "cover", x) for x in RHO], color=INK2, ls="--", lw=1.8, marker="o", ms=4,
                label=NAME["cover"])
        for k in ("base", "learned"):
            ax.plot(RHO, [rate(recs, k, x) for x in RHO], color=COL[k], lw=2.2, marker="o", ms=6, mec=SURF,
                    label=NAME[k])
        ax.plot(RHO, [rate(recs, "learned", x, cert=True) for x in RHO], color=COL["learned"], lw=2, ls=(0, (4, 2)),
                marker="s", ms=5, label=NAME["cert"])
        ax.set_title(f"d = {d}   ({len(recs)} test maps)")
        ax.set_xticks(RHO)
        ax.set_xlabel("ρ = (R / R_c)^{d/2}  (signal-to-floor ratio)")
        ax.set_ylim(0, 1.03)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color="#ecebe6", lw=0.8)
        ax.set_axisbelow(True)
        summary[d] = {k: float(np.mean([r[k]["d"] == 0 for r in recs])) for k in ("base", "learned")}
        summary[d]["cover"] = float(np.mean([r["cover"] for r in recs]))
        summary[d]["cert_right"] = float(np.mean([r["cert2"]["Z"] >= r["cert2"]["thr1"] and r["cert2"]["d"] == 0 for r in recs]))
        summary[d]["cert_wrong"] = float(np.mean([r["cert2"]["Z"] >= r["cert2"]["thr1"] and r["cert2"]["d"] != 0 for r in recs]))
    axs[0].set_ylabel("% of maps where the lattice is recovered")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=11)
    fig.suptitle("Below R_c in dimension d: Fourier proposes, a learned verifier chooses (equal signal-to-floor ratio)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    os.makedirs(os.path.join(HERE, "..", "docs", "figures"), exist_ok=True)
    out = os.path.join(HERE, "..", "docs", "figures", "dims_comparison.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("written", out)
    for d, s in summary.items():
        print(d, {k: round(v, 3) for k, v in s.items()})


if __name__ == "__main__":
    main()
