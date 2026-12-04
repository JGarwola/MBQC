"""Resource-overhead analysis from the 1000-shot memory sweep.

Fits the sub-threshold bulk error model to the L=10 memory data:

    1 - S(d, sigma) = F(sigma) + L * B * (sigma/sigma_th)^(a * s_intra),

with s_intra = floor(d/3), L = 10, sigma_th = 0.113 (fitted crossing,
sweeps/fit_thresholds.py), F(sigma) the d-independent readout floor
(free per sigma), and (B, a) global. The per-layer logical error rate
    eps_layer(d, sigma) = B * (sigma/sigma_th)^(a * s_intra)
is then inverted to give the code distance, and hence the physical-qubit
footprint, required to reach a target logical error per gate
(Lambda_G = 10 layers, the compact-braid CNOT depth).

Physical qubits per logical qubit per layer, measured from the lattice
generator (d, nodes/layer): (6,291), (9,626), (12,1087), (15,1674);
quadratic fit n(d) = 7.0 d^2 + 7.1 d - 3 reproduces all four.

Outputs: results/overhead_fit.json, figures/overhead_1000.pdf (+ paper copy)
Squeezing convention: s[dB] = -10 log10(2 sigma^2)  (vacuum variance 1/2).
"""
import os as _os
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

import json, glob, collections, math
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False
import matplotlib.pyplot as plt

SIGMA_TH = 0.113
L_MEM = 10
LAMBDA_G = 10          # layers per gate for the per-gate error target
DS = (6, 9, 12, 15)
FIT_SIGS = (0.085, 0.09, 0.095, 0.1, 0.105)   # sub-threshold window;
# including 0.11 (or dropping 0.105) moves (B, a) by ~10% — quoted in text
CURVES = (0.06, 0.07, 0.08, 0.09)     # operating points drawn in the figure
HEADLINES = (0.06, 0.08)              # operating points quoted in the text

# MBQC_RESULTS_TAG="_v2": corrected-noise-model (v2) data; sigma_th comes
# from results/threshold_fits_v2.json, fit window by the rule in sweeps/v2_settings.py
TAG = _os.environ.get("MBQC_RESULTS_TAG", "")
if TAG:
    import sys as _sys
    _sys.path.insert(0, _os.path.join(REPO_ROOT, "sweeps"))
    import v2_settings as V2
    with open(_os.path.join(REPO_ROOT, f"results/threshold_fits{TAG}.json")) as _f:
        SIGMA_TH = round(json.load(_f)["memory_L10"]["sigma_th"], 4)
    CURVES = V2.OVERHEAD_CURVES
    HEADLINES = V2.OVERHEAD_HEADLINES


def dB(sig):
    return -10.0 * math.log10(2.0 * sig * sig)


def nodes_per_layer(d):
    return 7.0 * d * d + 7.1 * d - 3.0


def load_mem():
    tab = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(_os.path.join(REPO_ROOT, f'results/mem_1000{TAG}/*.json')):
        j = json.load(open(f))
        if (j.get("noise_model") == "v2") != bool(TAG):
            continue                  # chunk of the other noise model
        if TAG:
            V2.check_provenance(j, f)
        tab[(j['d'], j['sig_0'])][0] += j['n_ok']
        tab[(j['d'], j['sig_0'])][1] += j['shots']
    return tab


def fit_bulk(tab, fit_sigs):
    sigs = [s for s in fit_sigs if all((d, s) in tab for d in DS)]
    rows = [(d, s) for s in sigs for d in DS]
    E = np.array([1 - tab[k][0] / tab[k][1] for k in rows])
    n = np.array([tab[k][1] for k in rows], float)
    w = 1.0 / np.sqrt(np.maximum(E * (1 - E), 1e-4) / n)
    ell = np.array([math.floor(k[0] / 3) for k in rows], float)
    sig = np.array([k[1] for k in rows])

    def resid(theta):
        F = dict(zip(sigs, theta[:len(sigs)]))
        lnB, a = theta[len(sigs):]
        model = (np.array([F[s] for s in sig])
                 + L_MEM * np.exp(lnB) * (sig / SIGMA_TH) ** (a * ell))
        return (model - E) * w

    x0 = np.concatenate([np.full(len(sigs), 0.03), [math.log(0.02), 2.0]])
    lb = np.concatenate([np.zeros(len(sigs)), [-10, 0.2]])
    ub = np.concatenate([np.full(len(sigs), 0.5), [3, 20]])
    res = least_squares(resid, x0, bounds=(lb, ub))
    F = dict(zip(sigs, res.x[:len(sigs)]))
    B, a = math.exp(res.x[len(sigs)]), res.x[len(sigs) + 1]
    return F, B, a, float(np.sum(res.fun ** 2) / (len(E) - len(res.x)))


def main():
    tab = load_mem()
    fit_sigs = (V2.window_sigs(tab, *V2.OVERHEAD_ERR, below=SIGMA_TH) if TAG
                else FIT_SIGS)
    F, B, a, chi2 = fit_bulk(tab, fit_sigs)
    print(f"fit: B={B:.4f}  a={a:.3f}  chi2/dof={chi2:.2f}")
    for s, f in F.items():
        print(f"  floor F({s:.3f}) = {f:.4f}   [4p ~ {f/4:.4f} per readout qubit]")

    # per-layer error at the fitted points (sanity print)
    for s in F:
        eps = [B * (s / SIGMA_TH) ** (a * math.floor(d / 3)) for d in DS]
        print(f"  eps_layer(sigma={s:.3f}): "
              + "  ".join(f"d{d}={e:.2e}" for d, e in zip(DS, eps)))

    out = dict(sigma_th=SIGMA_TH, B=B, a=a, chi2_dof=chi2, fit_sigs=list(F),
               floors={f"{s:.3f}": v for s, v in F.items()},
               nodes_per_layer="7 d^2 + 7.1 d - 3", lambda_g=LAMBDA_G)
    with open(_os.path.join(REPO_ROOT, f'results/overhead_fit{TAG}.json'), 'w') as f:
        json.dump(out, f, indent=1)

    # ---- overhead figure (paper style) ------------------------------------
    import sys
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import paper_style as ps
    ps.use_house_style()
    colors = dict(zip(CURVES, ("#440154", "#3b528b", "#21918c", "#5ec962")))
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    targets = np.logspace(-15, -2.0, 200)
    for s0 in CURVES:
        r = (s0 / SIGMA_TH)
        # per-gate budget: LAMBDA_G * B * r^(a*s_intra) <= eps
        s_int = np.log(targets / (LAMBDA_G * B)) / (a * np.log(r))
        s_int = np.maximum(s_int, 1.0)
        d = 3.0 * s_int
        nq = nodes_per_layer(d)
        ax.plot(targets, nq, lw=1.3, color=colors[s0],
                label=rf"$\sigma_0={s0:g}$ ({dB(s0):.1f} dB)")
        # emphasise the simulated range d<=15; beyond is extrapolation
        m = d <= 15.0
        ax.plot(targets[m], nq[m], lw=3.4, alpha=0.3, color=colors[s0])
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.invert_xaxis()
    ax.set_xlabel(r"target logical error per gate ($\Lambda_G=10$ layers)")
    ax.set_ylabel("physical qubits / logical qubit")
    ax.grid(True, color="0.92", lw=0.5, which='both')
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    ps.save(fig, "overhead_1000")

    # headline numbers for the text
    for s0 in HEADLINES:
        for tgt in (1e-6, 1e-10):
            r = s0 / SIGMA_TH
            s_int = math.log(tgt / (LAMBDA_G * B)) / (a * math.log(r))
            d = 3 * s_int
            print(f"sigma0={s0} ({dB(s0):.1f} dB), target {tgt:g}: "
                  f"s_intra={s_int:.1f}, d={d:.0f}, "
                  f"qubits/layer={nodes_per_layer(d):.0f}")


if __name__ == '__main__':
    main()
