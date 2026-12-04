r"""House style for the paper's Simulation Results figures.

Single source of truth for the format shared by every results figure
(established in sweeps/plot_paper_results_single.py): serif 8 pt fonts,
the viridis code-distance palette, open per-d markers, light grid,
squeezing-dB secondary axis, and in-axes tags instead of titles
(panel descriptions live in the LaTeX captions).

Single-column panels are 3.4 in wide; full-width (figure*) panels
should be authored at TEXTWIDTH so \includegraphics renders the fonts
at the same optical size as the single-column figures.

Text is typeset by LaTeX with the paper's own font setup (revtex4-2 +
\usepackage{times}: Times text, Computer Modern math), the same as the
lattice figures in figures/scripts/.  Figures are saved as PDF only.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
PAPER_FIG = os.environ.get("MBQC_PAPER_FIG", os.path.join(REPO_ROOT, "paper", "figures"))

DS = (6, 9, 12, 15)
COLORS = {6: "#440154", 9: "#3b528b", 12: "#21918c", 15: "#5ec962"}
MARKERS = {6: "o", 9: "s", 12: "^", 15: "D"}
TEXTWIDTH = 7.05          # revtex4-2 \textwidth in inches
PAPER_PREAMBLE = r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}"


def use_house_style():
    """Apply the shared rcParams. Call AFTER any import that sets its own
    module-level rcParams (e.g. plot_mem_nb)."""
    plt.rcParams.update({
        # "Computer Modern Roman" makes matplotlib add no font package of
        # its own, so the preamble's \usepackage{times} sets the text font
        # and math stays Computer Modern, exactly as in the paper.
        "text.usetex": True, "text.latex.preamble": PAPER_PREAMBLE,
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    })


def style(ax):
    ax.grid(True, color="0.92", lw=0.5)
    ax.set_axisbelow(True)


def series(ax, x, y, e, d, ls="-", label=None, **kw):
    """One code-distance curve in the house errorbar style."""
    return ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d],
                       ls=ls, ms=2.5, mew=0.5, mfc="white", capsize=1.5,
                       elinewidth=0.6, label=label, **kw)


def sig_to_dB(sig):
    sig = np.asarray(sig, float)
    return -10.0 * np.log10(np.maximum(2.0 * sig * sig, 1e-12))


def dB_to_sig(s):
    return np.sqrt(0.5 * 10.0 ** (-np.asarray(s, float) / 10.0))


def add_dB_axis(ax):
    secax = ax.secondary_xaxis("top", functions=(sig_to_dB, dB_to_sig))
    secax.set_xlabel("noise parameter (dB)", fontsize=7, labelpad=8)
    secax.tick_params(labelsize=7, length=2)
    secax.spines["top"].set_linewidth(0.6)
    return secax


def tag(ax, text, xy=(0.97, 0.05), ha="right", va="bottom"):
    ax.annotate(text, xy=xy, xycoords="axes fraction", ha=ha, va=va,
                fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none",
                                        alpha=0.85, pad=1.5))


def panel_label(ax, letter, dx=-30, dy=6):
    """Panel letter "(a)", "(b)" in the top-left corner, outside the axes
    (left of the y tick labels, level with the top spine)."""
    ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                ha="left", va="bottom", fontsize=9)


def save(fig, name, paper=None):
    """Save the PDF in paper/figures/ (paper figures) or figures/ (the rest).

    The paper shows the corrected-model data, so by default a figure is
    copied only when MBQC_RESULTS_TAG is set.  Without it the figure is
    saved as <name>_v1.pdf and kept out of the paper.  ``paper=True`` forces
    the copy for figures that do not depend on the sweep data."""
    if paper is None:
        paper = bool(os.environ.get("MBQC_RESULTS_TAG"))
        if not paper:
            name += "_v1"
    out = os.path.join(PAPER_FIG if paper else FIG_DIR, name)
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out + ".pdf")
