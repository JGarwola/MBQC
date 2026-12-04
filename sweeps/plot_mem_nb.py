"""Bulk-threshold crossing from the noiseless-boundary L=10 memory sweep.

Loads results/mem_nb_1000_success.csv (mem_nb_aggregate.py output), fits
the same finite-size scaling ansatz as fit_thresholds.py (S = A + Bx +
Cx^2, x = (sig - sig_th)*ell, ell = floor(d/3), nu fixed to 1) with a
binomial bootstrap, and draws the two-panel figure:

  Left:  logical error rate vs sig_0 per d (+ dB top axis), fitted
         sig_th band marked.
  Right: data collapse — error rate vs x = (sig - sig_th)*ell on the
         fit window.

Writes results/mem_nb_threshold_fit.json and
figures/mem_nb_threshold.pdf.
"""
import os as _os
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

import csv, json
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

CSV = _os.path.join(REPO_ROOT, "results/mem_nb_1000_success.csv")
OUT_FIG = _os.path.join(REPO_ROOT, "figures/mem_nb_threshold")
OUT_JSON = _os.path.join(REPO_ROOT, "results/mem_nb_threshold_fit.json")

DS = (6, 9, 12, 15)
FIT_LO, FIT_HI = 0.1050, 0.1300   # window bracketing the crossing; above
                                  # 0.130 the 0.5 saturation flattens the
                                  # curves and the quadratic ansatz breaks
N_BOOT = 1000
RNG = np.random.default_rng(20260728)
COLORS = {6: "#4053d3", 9: "#00b25d", 12: "#e6a176", 15: "#b51d14"}


def sig_to_dB(sig):
    sig = np.maximum(np.asarray(sig, dtype=float), 1e-9)
    return -10 * np.log10(2 * sig**2)


def dB_to_sig(s):
    return np.sqrt(0.5 * 10 ** (-np.asarray(s, dtype=float) / 10))


def load():
    pts = {}
    for r in csv.DictReader(open(CSV)):
        pts[(int(r["d"]), round(float(r["sig_0"]), 5))] = \
            (int(r["n_ok"]), int(r["shots"]))
    return pts


def ansatz_fit(points, lo, hi, p0_sigma=0.12):
    rows = [(d, s, ok, n) for (d, s), (ok, n) in points.items()
            if lo <= s <= hi]
    d = np.array([r[0] for r in rows], float)
    ell = np.floor(d / 3)
    s = np.array([r[1] for r in rows])
    ok = np.array([r[2] for r in rows], float)
    n = np.array([r[3] for r in rows], float)

    def model(X, sth, A, B, C):
        sig, l = X
        x = (sig - sth) * l
        return A + B * x + C * x * x

    def fit(p):
        err = np.sqrt(np.maximum(p * (1 - p), 1e-4) / n)
        popt, _ = curve_fit(model, (s, ell), p, sigma=err,
                            p0=(p0_sigma, 0.6, -2, -3), maxfev=20000)
        return popt

    popt = fit(ok / n)
    boots = []
    for _ in range(N_BOOT):
        try:
            boots.append(fit(RNG.binomial(n.astype(int), ok / n) / n)[0])
        except Exception:
            pass
    b = np.array(boots)
    return dict(sigma_th=float(popt[0]), A=float(popt[1]),
                B=float(popt[2]), C=float(popt[3]),
                ci16=float(np.percentile(b, 16)),
                ci84=float(np.percentile(b, 84)),
                n_boot_ok=len(b), window=[lo, hi])


def main():
    pts = load()
    fitres = ansatz_fit(pts, FIT_LO, FIT_HI)
    sth, lo16, hi84 = fitres["sigma_th"], fitres["ci16"], fitres["ci84"]
    with open(OUT_JSON, "w") as f:
        json.dump(fitres, f, indent=1)
    print(f"bulk sigma_th = {sth:.4f} [{lo16:.4f}, {hi84:.4f}] "
          f"({sig_to_dB(sth):.1f} dB), window {FIT_LO}-{FIT_HI}, "
          f"boot {fitres['n_boot_ok']}")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    sigs = sorted({s for (_, s) in pts})
    for d in DS:
        e = np.array([1 - pts[(d, s)][0] / pts[(d, s)][1] for s in sigs])
        se = np.sqrt(np.maximum(e * (1 - e), 1e-9)
                     / np.array([pts[(d, s)][1] for s in sigs]))
        axL.errorbar(sigs, e, yerr=se, marker="o", ms=4, lw=1.6, capsize=2,
                     color=COLORS[d], label=f"d = {d}")
    axL.axvspan(lo16, hi84, color="0.85", zorder=0)
    axL.axvline(sth, ls="--", color="0.4", lw=1.2)
    axL.annotate(rf"$\sigma_{{\rm th}}^{{\rm bulk}}$ = {sth:.4f}",
                 xy=(sth, 0.06), xytext=(sths := sth - 0.0135, 0.30),
                 arrowprops=dict(arrowstyle="->", color="0.35"), fontsize=11)
    axL.set_xlabel(r"GKP noise  $\sigma_0$")
    axL.set_ylabel("logical error rate  (L = 10 memory, noiseless boundary)")
    axL.legend(frameon=False, loc="upper left")
    top = axL.secondary_xaxis("top", functions=(sig_to_dB, dB_to_sig))
    top.set_xlabel("noise parameter (dB)")

    win = [s for s in sigs if FIT_LO <= s <= FIT_HI]
    for d in DS:
        ell = d // 3
        x = [(s - sth) * ell for s in win]
        e = np.array([1 - pts[(d, s)][0] / pts[(d, s)][1] for s in win])
        se = np.sqrt(np.maximum(e * (1 - e), 1e-9)
                     / np.array([pts[(d, s)][1] for s in win]))
        axR.errorbar(x, e, yerr=se, marker="o", ms=4, ls="none", capsize=2,
                     color=COLORS[d], label=f"d = {d}")
    xg = np.linspace(min((FIT_LO - sth) * 5, -0.02), (FIT_HI - sth) * 5, 200)
    axR.plot(xg, 1 - (fitres["A"] + fitres["B"] * xg + fitres["C"] * xg**2),
             color="0.3", lw=1.4, label="ansatz fit")
    axR.axvline(0, ls="--", color="0.6", lw=1)
    axR.set_xlabel(r"$x = (\sigma_0 - \sigma_{\rm th})\,\ell$,"
                   r"  $\ell = \lfloor d/3 \rfloor$")
    axR.set_ylabel("logical error rate")
    axR.legend(frameon=False, loc="upper left")

    fig.suptitle("Bulk threshold: L = 10 memory with noiseless input/readout "
                 "boundary (2000 shots/point)")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIG}.pdf")
    print(f"wrote {OUT_FIG}.pdf")


if __name__ == "__main__":
    main()
