"""Paper-style figure for the d=12 layer-scaling memory sweep
(results/mem_layers_d12/mem_layers_d12.csv) -> figures/mem_layers_d12_paper.

Left: logical error rate vs sigma_0, one curve per depth L (viridis over
L, dB top axis) -- the depth-independence below the knee.
Right: logical error rate vs L at fixed sigma_0 with weighted linear
fits; the legend quotes the per-layer slopes cited in the text
(<= 0.0007/layer for sigma_0 <= 0.10, 0.008(1)/layer at 0.11).

Working-figure version (with titles, for quick inspection):
sweeps/plot_mem_layers.py.
"""
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(REPO_ROOT, "sweeps"))

import csv, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paper_style as ps

ps.use_house_style()

CSV = _os.path.join(REPO_ROOT, "results/mem_layers_d12/mem_layers_d12.csv")
LAYERS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
SLICE_SIGS = [0.09, 0.10, 0.11, 0.12]
# MBQC_RESULTS_TAG="_v2": corrected-noise-model (v2) data and slices
TAG = _os.environ.get("MBQC_RESULTS_TAG", "")
if TAG:
    import v2_settings as V2
    CSV = _os.path.join(REPO_ROOT, f"results/mem_layers{TAG}/mem_layers{TAG}.csv")
    SLICE_SIGS = V2.LAYER_SLICES
SLICE_COLORS = dict(zip(SLICE_SIGS, ("#440154", "#3b528b", "#21918c", "#5ec962")))
SLICE_MARKERS = dict(zip(SLICE_SIGS, ("o", "s", "^", "D")))


def load():
    pts = {}
    for r in csv.DictReader(open(CSV)):
        L, sig = int(r["n_layers"]), float(r["sig_0"])
        shots, n_ok = int(r["shots"]), int(r["n_ok"])
        err = 1 - n_ok / shots
        se = math.sqrt(max(err * (1 - err), 1e-12) / shots)
        pts[(L, sig)] = (err, se, shots)
    return pts


def wls_line(Ls, e, se):
    """Weighted least-squares line e = a + b*L; returns a, b, sigma_b."""
    A = np.vstack([np.ones(len(Ls)), Ls]).T
    w = 1.0 / np.maximum(np.asarray(se), 1e-4) ** 2
    Aw = A * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(Aw, np.asarray(e) * np.sqrt(w), rcond=None)
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    return coef[0], coef[1], math.sqrt(cov[1, 1])


def main():
    pts = load()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(ps.TEXTWIDTH, 2.55))

    cmap = plt.get_cmap("viridis")
    for i, L in enumerate(LAYERS):
        sigs = sorted(s for (l, s) in pts if l == L)
        if not sigs:
            continue
        e = [pts[(L, s)][0] for s in sigs]
        se = [pts[(L, s)][1] for s in sigs]
        axL.errorbar(sigs, e, yerr=se, color=cmap(0.9 * i / (len(LAYERS) - 1)),
                     marker="o", ls="-", ms=2.0, mew=0.5, mfc="white",
                     capsize=1.5, elinewidth=0.6, label=rf"$L={L}$")
    axL.axhline(0.5, ls=":", color="0.35", lw=1.1, zorder=0)
    axL.set_xlabel(r"$\sigma_0$")
    axL.set_ylabel("logical error probability")
    ps.style(axL)
    ps.add_dB_axis(axL)
    axL.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4,
               frameon=True, facecolor="white", edgecolor="none",
               framealpha=1.0)
    ps.tag(axL, r"$d=12$ identity tube", xy=(0.03, 0.33), ha="left")

    print("per-layer slopes (WLS):")
    for s0 in SLICE_SIGS:
        Ls = [L for L in LAYERS if (L, s0) in pts]
        if len(Ls) < 3:
            continue
        e = [pts[(L, s0)][0] for L in Ls]
        se = [pts[(L, s0)][1] for L in Ls]
        a, b, db = wls_line(Ls, e, se)
        c = SLICE_COLORS[s0]
        axR.errorbar(Ls, e, yerr=se, color=c, marker=SLICE_MARKERS[s0],
                     ls="none", ms=2.5, mew=0.5, mfc="white", capsize=1.5,
                     elinewidth=0.6)
        xs = np.array([min(Ls), max(Ls)])
        axR.plot(xs, a + b * xs, ls="-", lw=1.0, color=c,
                 label=rf"$\sigma_0={s0:g}$")
        print(f"  sigma_0={s0:g}: slope = {b:+.5f} +- {db:.5f} per layer")
    axR.set_xlabel(r"number of identity layers  $L$")
    axR.set_ylabel("logical error probability")
    axR.set_xticks(LAYERS)
    leg = axR.legend(loc="upper left", frameon=True, framealpha=0.85,
                     edgecolor="none", facecolor="white")
    ps.style(axR)

    ps.panel_label(axL, "a")
    ps.panel_label(axR, "b")
    fig.tight_layout()
    ps.save(fig, "mem_layers_d12_paper")


if __name__ == "__main__":
    main()
