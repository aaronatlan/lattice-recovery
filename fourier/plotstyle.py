"""Shared figure style: fonts, grid, validated palette, legends below the axes, readable names.

Rules applied everywhere: English text, legend always outside the curves (below the axes, centered),
no overlap (constrained layout), log axes with plain-number ticks,
one color per lattice (validated categorical palette) and a blue ramp for the noise level a.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

INK, MUTED, GRID = "#1a1a19", "#6b6b66", "#e6e6e3"
# validated categorical palette (ΔE >= 9 under color-vision deficiency, low contrast compensated by
# visible legends and marker shapes)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5195"]
# blue sequential ramp, light to dark, for the noise level a (ordered)
RAMP = ["#6da7ec", "#4f93e6", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#0d366b"]
MARKS = ["o", "s", "^", "D", "v", "P", "X", "*"]

NAMES = {"Z2": "Z²", "yakir": "rotated rectangular (t = 1.41)", "hex": "hexagonal"}


def pretty(name):
    """Display name of a lattice: Z², hexagonal, rectangular (t = 1.5), rotated rectangular (t = 1.41). No proper names on figures."""
    if name in NAMES:
        return NAMES[name]
    if name.startswith("rect"):
        return f"rectangular (t = {name[4:]})"
    return name


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "regular",
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.facecolor": "white",
        "mathtext.default": "regular",
    })


def plain_log_ticks(ax, axis, ticks):
    """Ticks of a log axis as plain numbers (no 10^n), without minor ticks."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)
    import math
    a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}" if v >= 1e-3 else f"$10^{{{round(math.log10(v))}}}$"))
    a.set_minor_formatter(mt.NullFormatter())
    a.set_minor_locator(mt.NullLocator())


def legend_below(fig, handles, labels, ncol, y=0.0):
    """Single legend centered below the figure (no overlap with the axes)."""
    return fig.legend(handles, labels, loc="outside lower center", ncol=ncol, handlelength=2.2,
                      columnspacing=1.6, handletextpad=0.6)


def new_fig(w, h, nrows=1, ncols=1, **kw):
    return plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True, **kw)


def line_handle(color, marker="o", ls="-", label=""):
    return Line2D([0], [0], color=color, marker=marker, ls=ls, lw=1.6, ms=4.5, label=label)


def reserve(fig, top=0.86, bottom=0.0, left=0.01, right=0.99):
    """Explicitly reserves room for the suptitle (top) and legends (bottom): equal-aspect axes
    are resized after the layout is computed, which would otherwise overlap the title."""
    fig.get_layout_engine().set(rect=(left, bottom, right - left, top - bottom))


def suptitle(fig, text, y=0.995, **kw):
    return fig.suptitle(text, y=y, va="top", fontsize=11, **kw)
