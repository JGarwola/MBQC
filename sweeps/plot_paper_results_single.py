#!/usr/bin/env python3
"""Single-panel REVTeX figures for the paper's Results section.

Splits every multi-panel results figure into INDIVIDUAL single-column
(3.4 in) PDFs, to be stacked with \\includegraphics in LaTeX (panel
letters live in the \\caption, not in the bitmap). Same data + house
style as sweeps/plot_paper_results.py / plot_hdwell.py, which remain
the two-panel originals.

Produces (in figures/ AND the paper's figures/ dir):
  mem_1000_full / mem_1000_zoom          memory L=10 (full sweep / <= 0.105)
  cnot_1000_full / cnot_1000_zoom        braided CNOT joint success
  disloc_h_1000_xz / disloc_h_1000_zx    core-closure H vs identity controls
  hh_identity_1000_hh / hh_identity_1000_ctrl   core-closure H.H / volume ctrl
  hbs_arch_1000_xz / hbs_arch_1000_zx    arch-closure H (the standard) vs ctrl
  hbs_arch_1000_hh                       arch-closure H.H = Id vs Id^11 ctrl
  hdwell_1000_{xz,zx}_sig{008,009}       crossing-dwell 2x2, one per panel
"""
import csv
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

DS = [6, 9, 12, 15]
COLORS = {6: "#440154", 9: "#3b528b", 12: "#21918c", 15: "#5ec962"}
MARKERS = {6: "o", 9: "s", 12: "^", 15: "D"}

import sys
sys.path.insert(0, HERE)
import paper_style as ps
ps.use_house_style()


def style(ax):
    ax.grid(True, color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    # Keep ALL four spines: the original two-panel style hid top/right,
    # but the dB secondary axis re-adds a top spine, leaving a 3-sided
    # box whose missing right edge reads as a clipped figure at
    # single-column scale. Draw the closed box.


def series(ax, pts, d, ls="-", label=None):
    pts = sorted(pts)
    if not pts:
        return
    x, y, e = zip(*pts)
    ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d], ls=ls,
                ms=2.5, mew=0.5, mfc="white", capsize=1.5, elinewidth=0.6,
                label=label)


def sig_to_dB(sig):
    import numpy as _np
    sig = _np.asarray(sig, float)
    return -10.0 * _np.log10(_np.maximum(2.0 * sig * sig, 1e-12))


def dB_to_sig(s):
    import numpy as _np
    return _np.sqrt(0.5 * 10.0 ** (-_np.asarray(s, float) / 10.0))


def one_panel(name, per_d, ylabel, floor, xlim=None, extra_legend=None,
              tag=None, legend_loc="upper left"):
    """One standalone sigma-sweep panel with the dB secondary axis.

    `floor` is the (success) random-guess floor of the underlying data;
    since we now plot the logical error rate = 1 - success, it becomes
    the coin-flip error ceiling 1 - floor (0.5 single / 0.75 joint)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    for d in DS:
        for ls, pts, lab in per_d(d):
            series(ax, pts, d, ls=ls, label=lab)
    ceil = 1.0 - floor          # coin-flip logical-error level
    ax.axhline(ceil, color="0.45", lw=0.9, ls="--", zorder=0)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_ylim(-0.02, ceil + 0.05)
    style(ax)
    secax = ax.secondary_xaxis("top", functions=(sig_to_dB, dB_to_sig))
    # labelpad must clear the tick-label row at single-column scale
    # (tight_layout ignores secondary axes, so 1.5pt left the title
    # overlapping the dB tick numbers in the 3.4in panels).
    secax.set_xlabel("noise parameter (dB)", fontsize=7, labelpad=8)
    secax.tick_params(labelsize=7, length=2)
    secax.spines["top"].set_linewidth(0.6)
    if tag:
        ax.annotate(tag, xy=(0.97, 0.05), xycoords="axes fraction",
                    ha="right", va="bottom", fontsize=8.5,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.5))
    h, l = ax.get_legend_handles_labels()
    if extra_legend:
        h += extra_legend[0]
        l += extra_legend[1]
    ax.legend(h, l, loc=legend_loc, ncol=1, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    fig.tight_layout()
    ps.save(fig, name)


def read_simple(path, val, err=None):
    out = {d: [] for d in DS}
    with open(path) as f:
        for r in csv.DictReader(f):
            d = int(r["d"])
            v = float(r[val])
            if err and err in r:
                e = float(r[err])
            else:
                n = float(r.get("shots", 1000))
                e = math.sqrt(max(v * (1 - v), 0) / n)
            # plot logical error rate = 1 - success (SE symmetric under 1-v)
            out.setdefault(d, []).append((float(r["sig_0"]), 1.0 - v, e))
    return out


def read_kinds(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            k = (r["kind"], r.get("axis", ""), int(r["d"]))
            out.setdefault(k, []).append(
                (float(r["sig_0"]), 1.0 - float(r["fidelity"]),
                 float(r["stderr"])))
    return out


CTRL_HANDLES = ([Line2D([], [], color="0.4", ls="-", lw=1.0),
                 Line2D([], [], color="0.4", ls="--", lw=1.0)],
                ["Hadamard", "identity ctrl"])

# MBQC_RESULTS_TAG="_v2": corrected-noise-model (v2) data. Only the L=10
# memory figure is in the paper; the gate figures come from
# plot_paper_ft_gates.py, and the legacy figures below are not regenerated.
TAG = os.environ.get("MBQC_RESULTS_TAG", "")
if TAG:
    mem = read_simple(os.path.join(RES, f"mem_1000{TAG}_success.csv"), "success", "se")
    one_panel("mem_1000_full", lambda d: [("-", mem[d], rf"$d={d}$")],
              "logical error probability", 0.5, tag=r"$\bar{X}\to\bar{X}$")
    raise SystemExit

# --- memory L=10 -----------------------------------------------------------
mem = read_simple(os.path.join(RES, "mem_1000_success.csv"), "success", "se")
one_panel("mem_1000_full",
          lambda d: [("-", mem[d], rf"$d={d}$")],
          r"logical error rate $\bar{X}\to\bar{X}$", 0.5)
one_panel("mem_1000_zoom",
          lambda d: [("-", [p for p in mem[d] if p[0] <= 0.105],
                      rf"$d={d}$")],
          r"logical error rate $\bar{X}\to\bar{X}$", 0.5)

# --- braided CNOT ----------------------------------------------------------
cnot = read_simple(os.path.join(RES, "cnot_1000_success.csv"),
                   "joint_fid", "se")
one_panel("cnot_1000_full",
          lambda d: [("-", cnot[d], rf"$d={d}$")],
          r"joint logical error rate", 0.25)
one_panel("cnot_1000_zoom",
          lambda d: [("-", [p for p in cnot[d] if p[0] <= 0.105],
                      rf"$d={d}$")],
          r"joint logical error rate", 0.25)

# --- dislocation Hadamard vs controls --------------------------------------
dh = read_kinds(os.path.join(RES, "disloc_h_1000_sweep.csv"))
one_panel("disloc_h_1000_xz",
          lambda d: [("-", dh.get(("H", "XZ", d), []), rf"$d={d}$"),
                     ("--", dh.get(("ctrl", "ZZ", d), []), None)],
          r"logical error rate", 0.5,
          extra_legend=CTRL_HANDLES,
          tag=r"$\bar{X}\to\bar{Z}$")
one_panel("disloc_h_1000_zx",
          lambda d: [("-", dh.get(("H", "ZX", d), []), rf"$d={d}$"),
                     ("--", dh.get(("ctrl", "XX", d), []), None)],
          r"logical error rate", 0.5,
          extra_legend=CTRL_HANDLES,
          tag=r"$\bar{Z}\to\bar{X}$")

# --- H.H = Id ---------------------------------------------------------------
hh = read_kinds(os.path.join(RES, "hh_identity_1000_sweep.csv"))
one_panel("hh_identity_1000_hh",
          lambda d: [("-", hh.get(("HH", "", d), []), rf"$d={d}$")],
          r"logical error rate $\bar{X}\to\bar{X}$", 0.5,
          tag=r"$\bar{H}\cdot\bar{H}$")
one_panel("hh_identity_1000_ctrl",
          lambda d: [("-", hh.get(("ctrl", "", d), []), rf"$d={d}$")],
          r"logical error rate $\bar{X}\to\bar{X}$", 0.5,
          tag="identity ctrl")

# --- arch-closure Hadamard (the standard) vs the same reused controls -------
# Controls are gate-independent, so the arch sweep reuses the midline sweep's
# Id^7 (ctrl7) and Id^11 (ctrl11) points; see sweeps/hbs_arch_aggregate.py.
arch = read_kinds(os.path.join(RES, "hbs_arch_1000_sweep.csv"))
one_panel("hbs_arch_1000_xz",
          lambda d: [("-", arch.get(("H", "XZ", d), []), rf"$d={d}$"),
                     ("--", arch.get(("ctrl7", "ZZ", d), []), None)],
          r"logical error rate", 0.5,
          extra_legend=CTRL_HANDLES,
          tag=r"$\bar{X}\to\bar{Z}$")
one_panel("hbs_arch_1000_zx",
          lambda d: [("-", arch.get(("H", "ZX", d), []), rf"$d={d}$"),
                     ("--", arch.get(("ctrl7", "XX", d), []), None)],
          r"logical error rate", 0.5,
          extra_legend=CTRL_HANDLES,
          tag=r"$\bar{Z}\to\bar{X}$")
# d=15 ctrl11 has no points above sig_0=0.11 (see hbs-arch sweep notes); the
# dashed d=15 control therefore stops short rather than being extrapolated.
one_panel("hbs_arch_1000_hh",
          lambda d: [("-", arch.get(("HH", "XX", d), []), rf"$d={d}$"),
                     ("--", arch.get(("ctrl11", "XX", d), []), None)],
          r"logical error rate $\bar{X}\to\bar{X}$", 0.5,
          extra_legend=([Line2D([], [], color="0.4", ls="-", lw=1.0),
                         Line2D([], [], color="0.4", ls="--", lw=1.0)],
                        [r"$\bar{H}\cdot\bar{H}$", r"$\mathrm{Id}^{\times11}$ ctrl"]),
          tag=r"$\bar{H}\cdot\bar{H}$ (arch)")

# --- crossing dwell (2x2 -> four singles) -----------------------------------
ZCS = (2, 4, 6, 8)
CTRL_AXIS = {"XZ": "ZZ", "ZX": "XX"}
AXIS_TAG = {"XZ": r"$\bar X\!\to\!\bar Z$", "ZX": r"$\bar Z\!\to\!\bar X$"}

tab = defaultdict(lambda: [0, 0])
for f in glob.glob(os.path.join(RES, "hdwell/chunks/*.json")):
    j = json.load(open(f))
    k = (j["kind"], j["axis"], j.get("zc"), j["d"], j["sig_0"])
    tab[k][0] += j["successes"]
    tab[k][1] += j["shots"]

for sig in (0.08, 0.09):
    for ax_name in ("XZ", "ZX"):
        fig, ax = plt.subplots(figsize=(3.4, 2.55))
        for d in (6, 9, 12):
            x, y, e = [], [], []
            for zc in ZCS:
                ok, n = tab[("H", ax_name, zc, d, sig)]
                p = 1.0 - ok / n          # logical error rate
                x.append(zc); y.append(p)
                e.append(math.sqrt(p * (1 - p) / n))
            ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d],
                        ms=2.5, mew=0.5, mfc="white", capsize=1.5,
                        elinewidth=0.6, label=rf"$d={d}$")
            okc, nc = tab[("ctrl", CTRL_AXIS[ax_name], None, d, sig)]
            ax.axhline(1.0 - okc / nc, ls="--", lw=0.9, color=COLORS[d],
                       alpha=0.8, zorder=0)
        style(ax)
        ax.set_xticks(ZCS)
        ax.set_xlabel(r"crossing layer $z_c$   (fixed volume, $T=13$)")
        ax.set_ylabel("logical error rate")
        ax.annotate(rf"{AXIS_TAG[ax_name]},  $\sigma_0={sig:.2f}$",
                    xy=(0.97, 0.95), xycoords="axes fraction",
                    ha="right", va="top", fontsize=8.5,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.5))
        h, l = ax.get_legend_handles_labels()
        h.append(Line2D([], [], color="0.4", ls="--", lw=0.9))
        l.append("identity ctrl")
        ax.legend(h, l, frameon=False, loc="lower left", ncol=2)
        fig.tight_layout()
        ps.save(fig, f"hdwell_1000_{ax_name.lower()}_sig{sig:.2f}"
                   .replace("0.", "0"))
