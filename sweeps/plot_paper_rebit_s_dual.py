#!/usr/bin/env python3
"""Single-panel REVTeX figures of the dualized rebit S-bar.

House style of sweeps/paper_style.py (3.4 in single-column panels, logical
error rate, dB secondary axis).  Series are gate FORMS at the fixed
template (12, 6), not code distances.

  rebit_s_dual_1000_a   run A (X-bar inputs): joint two-rebit error, with
                        the Id^12 X->X joint control
  rebit_s_dual_1000_b   run B (Z-bar inputs): I/R-rebit error (the only
                        scoreable rebit), with two Id^12 controls: Z->Z
                        (same input sector) and the X-bar X-bar parity of
                        X->X (same readout type, since run B reads the
                        two-rebit X image of Z-bar_{I/R})

MBQC_RESULTS_TAG=_v2 plots the corrected-noise-model data (the dualized
arch form, as in the paper); without it the v1 comparison of the original,
displaced and arch forms.
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, HERE)
import paper_style as ps

ps.use_house_style()

FORMS = {  # form -> (color, marker), viridis anchors as in the d-palette
    "original": ("#440154", "o"),
    "displaced": ("#21918c", "s"),
    "arch": ("#5ec962", "^"),
}
CTRL = "0.4"


def read_cases(path, error_of):
    """case -> sorted [(sig, error, se)]; ``error_of(row)`` gives the error."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            e, n = error_of(r), float(r["shots"])
            out.setdefault(r["case"], []).append(
                (float(r["sig_0"]), e, math.sqrt(max(e * (1 - e), 0) / n)))
    return {k: sorted(v) for k, v in out.items()}


def joint(r):
    return 1 - float(r["fidelity"])


def rebit_a(r):
    return 1 - float(r["fid_q0"])


def parity(r):
    """Error of the parity of the two readouts (exactly one wrong):
    2 (1 - P_both_right) - (P_q0_wrong + P_q1_wrong)."""
    return (2 * (1 - float(r["fidelity"]))
            - (1 - float(r["fid_q0"])) - (1 - float(r["fid_q1"])))


def one_panel(name, series, ylabel, ceiling, tag, ctrl_legend,
              tag_xy=(0.97, 0.05), tag_ha="right"):
    """``series``: (points, form or None for a control, linestyle, label)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    for pts, form, ls, label in series:
        x, y, e = zip(*pts)
        color, marker = FORMS[form] if form else (CTRL, None)
        ax.errorbar(x, y, yerr=e, color=color, marker=marker, ls=ls, ms=2.5,
                    mew=0.5, mfc="white", capsize=1.5, elinewidth=0.6,
                    label=label)
    ax.axhline(ceiling, color="0.75", lw=0.6, ls="--", zorder=0)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, ceiling + 0.05)
    ps.style(ax)
    ps.add_dB_axis(ax)
    ps.tag(ax, tag, xy=tag_xy, ha=tag_ha)
    h, l = ax.get_legend_handles_labels()
    for ls, label in ctrl_legend:
        h.append(Line2D([], [], color=CTRL, ls=ls, lw=1.0))
        l.append(label)
    ax.legend(h, l, frameon=False, loc="upper left")
    fig.tight_layout()
    ps.save(fig, name)


TAG = os.environ.get("MBQC_RESULTS_TAG", "")
if TAG:
    ctrl = os.path.join(RES, f"rebit_s{TAG}_sweep.csv")
    dual = os.path.join(RES, f"rebit_s_dual{TAG}_sweep.csv")
    one_panel("rebit_s_dual_1000_a",
              [(read_cases(dual, joint)["dA_arch"], "arch", "-",
                r"$\bar{S}$ (dualized, arch)"),
               (read_cases(ctrl, joint)["c_XX"], None, "--", None)],
              "joint logical error rate", 0.75, r"run A ($\bar X$ inputs)",
              [("--", "identity ctrl")])
    one_panel("rebit_s_dual_1000_b",
              [(read_cases(dual, rebit_a)["dB_arch"], "arch", "-",
                r"$\bar{S}$ (dualized, arch)"),
               (read_cases(ctrl, rebit_a)["c_ZZ"], None, "--", None),
               (read_cases(ctrl, parity)["c_XX"], None, ":", None)],
              r"$I/R$-rebit logical error rate", 0.5, r"run B ($\bar Z$ inputs)",
              [("--", r"ctrl $\bar Z\to\bar Z$"),
               (":", r"ctrl $\bar X\bar X$ parity")],
              tag_xy=(0.04, 0.40), tag_ha="left")
else:
    orig = os.path.join(RES, "rebit_s_1000_sweep.csv")
    dual = os.path.join(RES, "rebit_s_dual_1000_sweep.csv")
    one_panel("rebit_s_dual_1000_a",
              [(read_cases(orig, joint)["S_A"], "original", "-", "original"),
               (read_cases(dual, joint)["dA_disp"], "displaced", "-", "dualized, displaced"),
               (read_cases(dual, joint)["dA_arch"], "arch", "-", "dualized, arch"),
               (read_cases(orig, joint)["c_XX"], None, "--", None)],
              "joint logical error rate", 0.75, r"run A ($\bar X$ inputs)",
              [("--", "identity ctrl")])
    one_panel("rebit_s_dual_1000_b",
              [(read_cases(orig, rebit_a)["S_B"], "original", "-", "original"),
               (read_cases(dual, rebit_a)["dB_disp"], "displaced", "-", "dualized, displaced"),
               (read_cases(dual, rebit_a)["dB_arch"], "arch", "-", "dualized, arch"),
               (read_cases(orig, rebit_a)["c_ZZ"], None, "--", None)],
              r"$I/R$-rebit logical error rate", 0.5, r"run B ($\bar Z$ inputs)",
              [("--", "identity ctrl")], tag_xy=(0.04, 0.40), tag_ha="left")
