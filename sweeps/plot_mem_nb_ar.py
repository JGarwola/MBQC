"""Fixed-aspect-ratio (L = 2d/3) noiseless-boundary crossing family:
aggregate + fit + figure.

Aggregates the AR chunks (memory_nb_d{d}_L{2d/3}_*.json, X basis) into
results/mem_nb_ar_success.csv, fits the plot_mem_nb.py finite-size
ansatz on a ceiling-safe window (the deep-L members saturate at 0.5 by
sigma ~ 0.127, which the quadratic collapse cannot represent, so the
default window stops at 0.1225), prints the inversion + pairwise-crossing
diagnostics (with bootstrap CIs), and draws the two-panel figure ->
figures/mem_nb_ar_threshold.pdf + results/mem_nb_ar_threshold_fit.json.
"""
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(REPO_ROOT, "sweeps"))

import csv, glob, json, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_mem_nb import ansatz_fit, DS
import paper_style as ps
from paper_style import COLORS, sig_to_dB, dB_to_sig

ps.use_house_style()

PAIRS = {6: 4, 9: 6, 12: 8, 15: 10}          # d -> L = 2d/3
SRC = _os.path.join(REPO_ROOT, "results/mem_nb_1000")
CSV_OUT = _os.path.join(REPO_ROOT, "results/mem_nb_ar_success.csv")
OUT_FIG = _os.path.join(REPO_ROOT, "figures/mem_nb_ar_threshold")
OUT_JSON = _os.path.join(REPO_ROOT, "results/mem_nb_ar_threshold_fit.json")
FIT_LO, FIT_HI = 0.1050, 0.1225   # ceiling-safe: max E ~ 0.43 at 0.1225
GRID_LO, GRID_HI = 0.0600, 0.1350
CROSS_LO, P0_SIGMA, ANNOT_DX = 0.1000, 0.12, 0.051
ANNOT_Y, LEGEND_R = 0.17, "upper left"
# MBQC_RESULTS_TAG="_v2": corrected-noise-model (v2) data and windows
TAG = _os.environ.get("MBQC_RESULTS_TAG", "")
if TAG:
    import v2_settings as V2
    SRC = _os.path.join(REPO_ROOT, f"results/mem_nb{TAG}")
    CSV_OUT = _os.path.join(REPO_ROOT, f"results/mem_nb_ar{TAG}_success.csv")
    OUT_JSON = _os.path.join(REPO_ROOT, f"results/mem_nb_ar{TAG}_threshold_fit.json")
    GRID_LO, GRID_HI = V2.AR_GRID     # fit window: rule applied in main()
    P0_SIGMA, ANNOT_DX = V2.ANSATZ_P0, -0.003
    ANNOT_Y, LEGEND_R = 0.04, "lower right"
    PAIRS = {d: 2 * d // 3 + 1 for d in PAIRS}  # noisy depth L - 1 = 2d/3
RNG = np.random.default_rng(7)


def aggregate():
    ok = collections.defaultdict(int)
    n = collections.defaultdict(int)
    for f in glob.glob(SRC + "/memory_nb_d*_c*.json"):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if (r.get("noise_model") == "v2") != bool(TAG):
            continue                  # chunk of the other noise model
        if TAG:
            V2.check_provenance(r, f)
        if "n_ok" not in r or not r.get("noiseless_boundary") \
                or r.get("basis", "X") != "X" \
                or PAIRS.get(r.get("d")) != r.get("n_layers"):
            continue
        k = (r["d"], round(r["sig_0"], 5))
        if not GRID_LO <= k[1] <= GRID_HI:
            continue
        ok[k] += r["n_ok"]; n[k] += r["shots"]
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["d", "n_layers", "sig_0", "n_ok",
                                          "shots", "success"])
        w.writeheader()
        for (d, s) in sorted(ok):
            w.writerow({"d": d, "n_layers": PAIRS[d], "sig_0": s,
                        "n_ok": ok[(d, s)], "shots": n[(d, s)],
                        "success": f"{ok[(d, s)] / n[(d, s)]:.6f}"})
    print(f"wrote {CSV_OUT} ({len(ok)} points)")
    return {k: (ok[k], n[k]) for k in ok}


def pair_crossing(pts, sigs, da, db, n_boot=400):
    """First sign change of E_db - E_da, linear interp, bootstrap CI."""
    def cross(eA, eB):
        diff = eB - eA
        for i in range(len(sigs) - 1):
            if diff[i] * diff[i + 1] < 0:
                t = diff[i] / (diff[i] - diff[i + 1])
                return sigs[i] + t * (sigs[i + 1] - sigs[i])
        return None

    def rates(d, resample):
        okv = np.array([pts[(d, s)][0] for s in sigs], float)
        nv = np.array([pts[(d, s)][1] for s in sigs], float)
        p = okv / nv
        if resample:
            p = RNG.binomial(nv.astype(int), p) / nv
        return 1 - p

    x0 = cross(rates(da, False), rates(db, False))
    boots = [c for _ in range(n_boot)
             if (c := cross(rates(da, True), rates(db, True))) is not None]
    if x0 is None or len(boots) < n_boot // 2:
        return x0, None, None
    return x0, float(np.percentile(boots, 16)), float(np.percentile(boots, 84))


def main():
    global FIT_LO, FIT_HI, CROSS_LO
    pts = aggregate()
    if TAG:
        FIT_LO, FIT_HI = V2.window(pts, *V2.FIT_ERR)
        CROSS_LO = FIT_LO
    sigs = sorted({s for (_, s) in pts})
    fitres = ansatz_fit(pts, FIT_LO, FIT_HI, P0_SIGMA)
    sth, lo16, hi84 = fitres["sigma_th"], fitres["ci16"], fitres["ci84"]
    ecross = 1 - fitres["A"]
    fit_wide = ansatz_fit(pts, FIT_LO, GRID_HI, P0_SIGMA)
    fitres["sigma_th_fullwindow"] = fit_wide["sigma_th"]
    print(f"AR family sigma_th = {sth:.4f} [{lo16:.4f}, {hi84:.4f}] "
          f"({sig_to_dB(sth):.1f} dB), crossing value E* = {ecross:.3f}, "
          f"window {FIT_LO}-{FIT_HI}, boot {fitres['n_boot_ok']} "
          f"(full-window check: {fit_wide['sigma_th']:.4f})")

    # pairwise crossings, crossing-window sigmas only: >= 0.10 excludes the
    # deep-sub-threshold tail (near-zero rates -> spurious sign flips),
    # <= FIT_HI excludes the 0.5-ceiling recrossings
    csigs = [s for s in sigs if CROSS_LO <= s <= FIT_HI]
    print(f"\npairwise crossings (first sign change, {CROSS_LO} <= sigma <= "
          f"{FIT_HI}, 400 boots):")
    xs = {}
    for i, da in enumerate(DS):
        for db in DS[i + 1:]:
            x0, l16, h84 = pair_crossing(
                {k: v for k, v in pts.items() if k[1] in csigs},
                csigs, da, db)
            xs[(da, db)] = x0
            ci = f" [{l16:.4f}, {h84:.4f}]" if l16 else ""
            print(f"  d{da} x d{db}: "
                  f"{x0:.4f}{ci}" if x0 else f"  d{da} x d{db}: none")

    # inversion diagnostic (the reason this family exists)
    print("\ninversion check (E_d15 - E_d6, + means inverted ordering):")
    for s in sigs:
        e6 = 1 - pts[(6, s)][0] / pts[(6, s)][1]
        e15 = 1 - pts[(15, s)][0] / pts[(15, s)][1]
        se = np.sqrt(e6 * (1 - e6) / pts[(6, s)][1]
                     + e15 * (1 - e15) / pts[(15, s)][1])
        mark = " <-- above fitted sigma_th" if s > sth else ""
        print(f"  sig={s:<8} d6={e6:.3f} d15={e15:.3f} "
              f"diff={e15 - e6:+.3f} ({(e15 - e6) / se:+.1f} sigma){mark}")
    with open(OUT_JSON, "w") as f:
        json.dump(fitres, f, indent=1)

    fig, (axLin, axR) = plt.subplots(1, 2, figsize=(ps.TEXTWIDTH, 2.55))
    for d in DS:
        e = np.array([1 - pts[(d, s)][0] / pts[(d, s)][1] for s in sigs])
        se = np.sqrt(np.maximum(e * (1 - e), 1e-9)
                     / np.array([pts[(d, s)][1] for s in sigs]))
        ps.series(axLin, sigs, e, se, d, label=rf"$d={d}$, $L={PAIRS[d]}$")
    axLin.axhline(0.5, ls=":", color="0.35", lw=1.1, zorder=0)
    axLin.axvspan(lo16, hi84, color="0.9", zorder=0)
    axLin.axvline(sth, ls="--", color="0.4", lw=0.8)
    axLin.set_xlabel(r"$\sigma_0$")
    ps.style(axLin)
    ps.add_dB_axis(axLin)
    axLin.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    axLin.annotate(rf"$\sigma_0^{{\rm th}}$ = {sth:.4f}",
                   xy=(sth, ecross), xytext=(sth - ANNOT_DX, ANNOT_Y),
                   arrowprops=dict(arrowstyle="->", color="0.35", lw=0.6),
                   fontsize=8)
    axLin.set_ylabel("logical error probability")

    win = [s for s in sigs if FIT_LO <= s <= FIT_HI]
    for d in DS:
        ell = d // 3
        x = [(s - sth) * ell for s in win]
        e = np.array([1 - pts[(d, s)][0] / pts[(d, s)][1] for s in win])
        se = np.sqrt(np.maximum(e * (1 - e), 1e-9)
                     / np.array([pts[(d, s)][1] for s in win]))
        ps.series(axR, x, e, se, d, ls="none", label=rf"$d={d}$")
    xg = np.linspace((FIT_LO - sth) * 5, (FIT_HI - sth) * 5, 200)
    axR.plot(xg, 1 - (fitres["A"] + fitres["B"] * xg + fitres["C"] * xg**2),
             color="0.3", lw=1.2, label="ansatz fit")
    axR.axvline(0, ls="--", color="0.6", lw=0.8)
    axR.set_xlabel(r"$x = (\sigma_0 - \sigma_0^{\rm th})\,s_{\rm intra}$,"
                   r"  $s_{\rm intra} = \lfloor d/3\rfloor$")
    axR.set_ylabel("logical error probability")
    axR.legend(frameon=False, loc=LEGEND_R)
    ps.style(axR)

    ps.panel_label(axLin, "a")
    ps.panel_label(axR, "b")
    fig.tight_layout()
    ps.save(fig, "mem_nb_ar_threshold")


if __name__ == "__main__":
    main()
