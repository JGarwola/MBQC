#!/usr/bin/env python3
"""Results figures of the fault-tolerant gates, single-column PDFs in the
paper's figures folder (same house style as plot_paper_results_single.py).

Each panel shows the gate (solid) and the memory with the same depth on the
same lattice (dashed), at d = 6, 9, 12, as logical error probability = 1 - success.
  cnot_ft_1000_xx / _zz   CNOT_ft, joint two-qubit error, X->X and Z->Z
                          (results/cnot_ft_v2/*.json)
  hft_1000_xz / _zx       arch Hadamard against the memory read in the
                          output basis (results/hft_v2_success.csv)
  hft_1000_hh             H.H against its memory, X->X and Z->Z
  sft_1000_a / _b         rebit S: run A' joint against the X->X memory,
                          run B' (I/R qubit) against the X->X memory's
                          two-qubit parity (results/sft_v2_success.csv)
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, HERE)
import paper_style as ps
ps.use_house_style()

DS = [6, 9, 12]
COLORS = {6: "#440154", 9: "#3b528b", 12: "#21918c"}
MARKERS = {6: "o", 9: "s", 12: "^"}


def sig_to_dB(sig):
    import numpy as np
    sig = np.asarray(sig, float)
    return -10.0 * np.log10(np.maximum(2.0 * sig * sig, 1e-12))


def dB_to_sig(s):
    import numpy as np
    return np.sqrt(0.5 * 10.0 ** (-np.asarray(s, float) / 10.0))


def series(ax, pts, d, ls="-", label=None):
    pts = sorted(pts)
    if pts:
        x, y, e = zip(*pts)
        ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d], ls=ls, ms=2.5, mew=0.5,
                    mfc="white", capsize=1.5, elinewidth=0.6, label=label)


def panel(name, gate, ctrl, ylabel, ceiling, legend, tag, letter=None):
    """gate, ctrl: d -> [(sig, error, se)]; ceiling: coin-flip error."""
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    for d in DS:
        series(ax, gate.get(d, []), d, "-", rf"$d={d}$")
        series(ax, ctrl.get(d, []), d, "--")
    ax.axhline(ceiling, color="0.45", lw=0.9, ls="--", zorder=0)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, ceiling + 0.05)
    ax.grid(True, color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    secax = ax.secondary_xaxis("top", functions=(sig_to_dB, dB_to_sig))
    secax.set_xlabel("noise parameter (dB)", fontsize=7, labelpad=8)
    secax.tick_params(labelsize=7, length=2)
    secax.spines["top"].set_linewidth(0.6)
    ax.annotate(tag, xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
                fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="0.4", ls="-", lw=1.0), Line2D([], [], color="0.4", ls="--", lw=1.0)]
    l += legend
    ax.legend(h, l, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    if letter:
        ps.panel_label(ax, letter)
    fig.tight_layout()
    ps.save(fig, name, paper=True)


def point(k, n):
    p = 1.0 - k / n
    return p, math.sqrt(p * (1 - p) / n)


def read_cnot():
    """(case, basis) -> d -> [(sig, joint error, se)]."""
    tot = defaultdict(lambda: [0, 0])
    for f in glob.glob(os.path.join(RES, "cnot_ft_v2", "*.json")):
        r = json.load(open(f))
        t = tot[(r["case"], r["basis"], r["d"], round(r["sig_0"], 5))]
        t[0] += r["n00"]
        t[1] += r["shots"]
    out = defaultdict(lambda: defaultdict(list))
    for (case, basis, d, s), (k, n) in tot.items():
        out[(case, basis)][d].append((s,) + point(k, n))
    return out


def read_csv(path, key):
    """key column -> d -> [(sig, error, se)]."""
    out = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            k, n = int(r["successes"]), int(r["shots"])
            out[r[key]][int(r["d"])].append((float(r["sig_0"]),) + point(k, n))
    return out


cnot = read_cnot()
for b in "XZ":
    panel(f"cnot_ft_1000_{b.lower()}{b.lower()}", cnot[("cnot", b)], cnot[("mem", b)],
          "joint logical error probability", 0.75, ["CNOT", "memory"], rf"$\bar{{{b}}}\to\bar{{{b}}}$",
          letter="a" if b == "X" else "b")

h = read_csv(os.path.join(RES, "hft_v2_success.csv"), "case")
panel("hft_1000_xz", h["H_XZ"], h["M1_ZZ"], "logical error probability", 0.5,
      [r"$\bar{H}$", "memory"], r"$\bar{X}\to\bar{Z}$", letter="a")
panel("hft_1000_zx", h["H_ZX"], h["M1_XX"], "logical error probability", 0.5,
      [r"$\bar{H}$", "memory"], r"$\bar{Z}\to\bar{X}$", letter="b")
panel("hft_1000_hh", h["HH_XX"], h["M2_XX"], "logical error probability", 0.5,
      [r"$\bar{H}\cdot\bar{H}$", "memory"], r"$\bar{H}\cdot\bar{H}$, $\bar{X}\to\bar{X}$")

s = read_csv(os.path.join(RES, "sft_v2_success.csv"), "series")
panel("sft_1000_a", s["S_A"], s["M_XX"], "joint logical error probability", 0.75,
      [r"$\bar{S}$", "memory"], r"$\bar{X}$ inputs", letter="a")
panel("sft_1000_b", s["S_B"], s["M_XX_par"], r"$I/R$ logical error probability", 0.5,
      [r"$\bar{S}$", r"memory $\bar{X}\bar{X}$ parity"], r"$\bar{Z}$ inputs", letter="b")
