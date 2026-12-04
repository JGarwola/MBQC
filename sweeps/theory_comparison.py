#!/usr/bin/env python3
"""Theory-vs-simulation comparison for the paper's theory section.

Pipeline (no free constants except one global O(1) amplitude A):
  1. Noise map: build the memory lattice, compute the GKP covariance kernel
     K = total_Sigma(G, sig_0=1)/1 once (Sigma_total = sig_0^2 K), and from it
     the per-qubit measurement flip rate p_q(sig_0) for every X-measured qubit.
  2. Theoretical threshold: solve mean-p(sig_th) = p_th^RHG for the published
     RHG measurement-error threshold p_th^RHG = 2.9% (band 2.5-3.3%).
     Also the local log-slope kappa = dln p/dln sig_0 (theory says the fitted
     exponent constant a = kappa/2).
  3. Theory curves, Eq. (Id_scaling):
        eps_X(sig_0; d) = 4 p(sig_0) + A * L * (p/p_th)^ceil(s_intra/2)
     with s_intra = d//3, L = 10; A is ONE global amplitude shared by all d
     (fitted on the sub-threshold window), plus the A=1 ab-initio curve.
  4. CNOT prediction, Eq. (cnot_scaling): doubled floor and doubled bulk
     multiplicity, eps_XX ~ 8 p + 2 A L (p/p_th)^ceil(s_intra/2) - no new
     constants.
Outputs: results/theory_comparison.json, figures/theory_vs_sim_1000.pdf

Run the kernel step on a compute node (srun --overlap); everything after
--plot-only reads the cached JSON.
"""
# --- repo path setup ------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (REPO_ROOT,):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------
import argparse, csv, json, math, types

import numpy as np

_sys.modules.setdefault("quimb", types.ModuleType("quimb"))
_sys.modules["quimb"].measure = lambda *a, **kw: None

RES = _os.path.join(REPO_ROOT, "results")
FIG = _os.path.join(REPO_ROOT, "figures")
# MBQC_RESULTS_TAG="_v2" reads/writes the corrected-noise-model (v2) tables
TAG = _os.environ.get("MBQC_RESULTS_TAG", "")
CACHE = _os.path.join(RES, f"theory_comparison{TAG}.json")

P_TH_RHG = 0.029          # published RHG measurement threshold (MWPM)
P_TH_BAND = (0.025, 0.033)
L_MEM = 10
# Fitted values the theory is compared with, and the sub-threshold window
# (the overhead-fit window of the same data set).
if TAG:
    _fits = json.load(open(_os.path.join(RES, f"threshold_fits{TAG}.json")))
    SIG_FIT_MEM = _fits["memory_L10"]["sigma_th"]
    SIG_FIT_CNOT = _fits["cnot_joint"]["sigma_th"]
    _overhead = json.load(open(_os.path.join(RES, f"overhead_fit{TAG}.json")))
    A_OVERHEAD = _overhead["a"]
    WINDOW_SIGS = tuple(_overhead["fit_sigs"])
    BULK_VAR = 67 / 3          # bulk X-measurement variance (Appendix A)
else:
    SIG_FIT_MEM, SIG_FIT_CNOT, A_OVERHEAD = 0.1130, 0.1087, 3.896
    WINDOW_SIGS = (0.085, 0.095, 0.105)
    BULK_VAR = None
FIT_WINDOW = tuple(float(x) for x in _os.environ.get(
    "MBQC_THEORY_WINDOW", f"{WINDOW_SIGS[0]},{WINDOW_SIGS[-1]}").split(","))
DS = [6, 9, 12, 15]


# ── step 1: noise map ────────────────────────────────────────────────────

def gkp_flip_prob(sig_eff, N=200):
    """Odd-GKP-bin probability for a centred Gaussian of std sig_eff."""
    from scipy.stats import norm
    n = np.arange(-N, N)
    a = (2 * n + 0.5) * math.sqrt(math.pi)
    b = (2 * n + 1.5) * math.sqrt(math.pi)
    return float(np.sum(norm.cdf(b / sig_eff) - norm.cdf(a / sig_eff)))


def kernel_variances(d, layers):
    """Per-X-measured-qubit unit-noise variances v^T K_q v on the Id lattice.

    Sigma_total = sig_0^2 * K (the GKP model is exactly quadratic in sig_0
    with no failed sites), so one call at sig_0=1 gives every noise value.
    The variance is taken along the quadrature each measurement reads
    (utils.noise_model.gkp_quadrature: X -> p in the v2 model).
    """
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    from utils.rhg_graph import generate_RHG_graph_with_MBQC_circuit
    from utils.circuit_builder import get_measurement_pattern_from_MBQC_model
    from utils.noise_model import gkp_quadrature, mode_covariances, total_Sigma
    version = "v2" if TAG else "v1"

    m = MBQC_3D_cluster_state(s1=d, s2=d, N=1)
    for _ in range(layers):
        m.Id(0)
    G = generate_RHG_graph_with_MBQC_circuit(d, d, 1, m)
    pattern = get_measurement_pattern_from_MBQC_model(
        d, d, m, input_logical_basis="X", output_logical_basis="X")
    if version == "v1":
        K, node_to_idx = total_Sigma(G, 1.0, macronodes=None, failed_sites=[],
                                     version="v1")
        M = K.shape[0] // 2
        covs = {q: K[np.ix_([i, i + M], [i, i + M])]
                for q, i in node_to_idx.items()}
    else:
        c, node_to_idx = mode_covariances(G, 1.0)
        covs = {q: c[i] for q, i in node_to_idx.items()}

    out = []
    for qubit, theta in pattern:
        # keep the X measurements only (string "Z" labels are Z readouts)
        if isinstance(theta, str) and theta == "Z":
            continue
        if qubit not in covs:
            continue
        th, _ = gkp_quadrature(theta, version)
        v = np.array([np.cos(th), np.sin(th)])
        out.append(float(v @ covs[qubit] @ v))
    return out


def build_noise_map(args):
    data = {"p_th_rhg": P_TH_RHG, "p_th_band": P_TH_BAND, "lattices": {}}
    for d, layers in [(6, 3), (9, 3)]:
        var1 = kernel_variances(d, layers)
        data["lattices"][f"d{d}_L{layers}"] = {
            "d": d, "layers": layers, "n_x_qubits": len(var1),
            "var1_mean": float(np.mean(var1)),
            "var1_median": float(np.median(var1)),
            "var1_p05": float(np.percentile(var1, 5)),
            "var1_p95": float(np.percentile(var1, 95)),
        }
        print(f"d={d} L={layers}: {len(var1)} X-qubits, "
              f"unit-noise var mean={np.mean(var1):.3f} "
              f"[{np.percentile(var1,5):.3f}, {np.percentile(var1,95):.3f}]")
    with open(CACHE, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {CACHE}")


# ── step 2+: analysis from the cached kernel ─────────────────────────────

def p_of_sigma(sig0, var1):
    return gkp_flip_prob(sig0 * math.sqrt(var1))


def solve_sigma_th(var1, p_target):
    lo, hi = 0.01, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if p_of_sigma(mid, var1) < p_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load_csv(name, col):
    pts = {}
    with open(_os.path.join(RES, name)) as f:
        for row in csv.DictReader(f):
            d = int(row["d"])
            pts.setdefault(d, []).append(
                (float(row["sig_0"]), 1.0 - float(row[col]),
                 float(row["se"])))
    return pts


def analyze_and_plot(args):
    data = json.load(open(CACHE))
    lat = data["lattices"]["d6_L3"]
    var1 = lat["var1_mean"]
    var1_lo, var1_hi = lat["var1_p05"], lat["var1_p95"]

    # -- threshold prediction ------------------------------------------------
    sig_th = solve_sigma_th(var1, P_TH_RHG)
    sig_th_band = (solve_sigma_th(var1, P_TH_BAND[0]),
                   solve_sigma_th(var1, P_TH_BAND[1]))
    # local log-slope kappa = dln p / dln sigma_0
    h = 1e-3

    def kappa_at(s):
        return ((math.log(p_of_sigma(s + h, var1)) -
                 math.log(p_of_sigma(s - h, var1))) /
                (math.log(s + h) - math.log(s - h)))

    kappa = kappa_at(sig_th)
    kappa_win = {f"{s:.3f}": kappa_at(s) for s in WINDOW_SIGS}

    mem = load_csv(f"mem_1000{TAG}_success.csv", "success")
    cnot = load_csv(f"cnot_1000{TAG}_success.csv", "joint_fid")

    def bulk(sig0, d, amp):
        p = p_of_sigma(sig0, var1)
        expo = math.ceil((d // 3) / 2)
        return amp * L_MEM * (p / P_TH_RHG) ** expo

    def eps_mem(sig0, d, amp):
        return 4 * p_of_sigma(sig0, var1) + bulk(sig0, d, amp)

    def eps_cnot(sig0, d, amp):
        return 8 * p_of_sigma(sig0, var1) + 2 * bulk(sig0, d, amp)

    # -- fit the single global amplitude A on the sub-threshold window -------
    lo, hi = FIT_WINDOW
    pts = [(s, e, se, d) for d in DS for (s, e, se) in mem[d]
           if lo <= s <= hi]
    amps = np.logspace(-2, 2, 400)
    chi2 = [sum(((eps_mem(s, d, A) - e) / max(se, 1e-3)) ** 2
                for s, e, se, d in pts) for A in amps]
    A_fit = float(amps[int(np.argmin(chi2))])
    chi2_dof = float(min(chi2) / max(len(pts) - 1, 1))

    # -- alternative exponent form: (p/p_th)^(s_intra/2), no ceiling ---------
    # (the effective-exponent form the overhead fit uses in the swept
    #  variable; distinguishes "wrong prefactor" from "wrong exponent")
    def eps_mem_alt(sig0, d, amp):
        p = p_of_sigma(sig0, var1)
        return 4 * p + amp * L_MEM * (p / P_TH_RHG) ** ((d // 3) / 2.0)

    chi2_alt = [sum(((eps_mem_alt(s, d, A) - e) / max(se, 1e-3)) ** 2
                    for s, e, se, d in pts) for A in amps]
    A_alt = float(amps[int(np.argmin(chi2_alt))])
    chi2_alt_dof = float(min(chi2_alt) / max(len(pts) - 1, 1))

    summary = {
        "var1_mean_d6": var1, "var1_band": [var1_lo, var1_hi],
        "var1_mean_d9": data["lattices"]["d9_L3"]["var1_mean"],
        "sigma_th_theory": sig_th, "sigma_th_theory_band": list(sig_th_band),
        "sigma_th_theory_d9": solve_sigma_th(
            data["lattices"]["d9_L3"]["var1_mean"], P_TH_RHG),
        "sigma_th_theory_bulk": (solve_sigma_th(BULK_VAR, P_TH_RHG)
                                 if BULK_VAR else None),
        "sigma_th_fitted_mem": SIG_FIT_MEM, "sigma_th_fitted_cnot": SIG_FIT_CNOT,
        "kappa_theory_at_th": kappa, "kappa_theory_window": kappa_win,
        "kappa_from_overhead_fit": 2 * A_OVERHEAD,
        "A_fit": A_fit, "chi2_dof": chi2_dof, "fit_window": FIT_WINDOW,
        "A_alt_halfdistance": A_alt, "chi2_alt_dof": chi2_alt_dof,
        "exponents_ceil": {d: math.ceil((d // 3) / 2) for d in DS},
    }
    data["summary"] = summary
    with open(CACHE, "w") as f:
        json.dump(data, f, indent=1)
    print(json.dumps(summary, indent=1))

    # -- figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLORS = {6: "#440154", 9: "#3b528b", 12: "#21918c", 15: "#5ec962"}
    MARKERS = {6: "o", 9: "s", 12: "^", 15: "D"}
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    })

    def style(ax):
        ax.grid(True, color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))

    # (a) noise map + threshold
    ax = axes[0]
    sg = np.linspace(0.04, 0.18, 200)
    pm = [p_of_sigma(s, var1) for s in sg]
    plo = [p_of_sigma(s, var1_lo) for s in sg]
    phi = [p_of_sigma(s, var1_hi) for s in sg]
    ax.fill_between(sg, plo, phi, color="#3b528b", alpha=0.18, lw=0,
                    label="per-qubit spread (5-95%)")
    ax.plot(sg, pm, color="#3b528b", label=r"mean $p(\sigma_0)$")
    ax.axhline(P_TH_RHG, color="0.4", lw=0.7, ls="--")
    ax.axhspan(*P_TH_BAND, color="0.75", alpha=0.25, lw=0)
    ax.axvline(sig_th, color="#b2182b", lw=0.9,
               label=rf"$\sigma_0^{{\rm th}}$ theory $={sig_th:.3f}$")
    ax.axvline(SIG_FIT_MEM, color="#2166ac", lw=0.9, ls=":",
               label=rf"$\sigma_0^{{\rm th}}$ fitted $={SIG_FIT_MEM:.3f}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 0.3)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel(r"per-measurement flip rate $p$")
    ax.text(0.05, P_TH_RHG * 1.6, r"$p_{\rm th}^{\rm RHG}=2.9\%$",
            fontsize=7, color="0.3")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("(a) noise map", fontsize=9)
    style(ax)

    # (b) memory: data vs theory
    ax = axes[1]
    for d in DS:
        pts_d = sorted(p for p in mem[d] if 0.065 <= p[0] <= 0.115)
        x, y, e = zip(*pts_d)
        ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d],
                    ls="none", ms=3.5, mew=0.5, mfc="white", capsize=1.5,
                    elinewidth=0.6, label=rf"$d={d}$")
        xs = np.linspace(0.065, 0.115, 120)
        ax.plot(xs, [eps_mem(s, d, A_fit) for s in xs],
                color=COLORS[d], lw=1.0)
        ax.plot(xs, [eps_mem(s, d, 1.0) for s in xs],
                color=COLORS[d], lw=0.6, ls=":", alpha=0.45)
    ax.axvspan(*FIT_WINDOW, color="0.9", alpha=0.4, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel("logical error rate")
    ax.set_title(rf"(b) memory $L=10$: $A={A_fit:.2f}$",
                 fontsize=9)
    ax.legend(loc="lower right", frameon=False, ncol=2,
              columnspacing=0.8, handletextpad=0.3)
    style(ax)

    # (c) CNOT: data vs doubled-memory prediction (no new constants)
    ax = axes[2]
    for d in DS:
        pts_d = sorted(p for p in cnot[d] if 0.065 <= p[0] <= 0.115)
        x, y, e = zip(*pts_d)
        ax.errorbar(x, y, yerr=e, color=COLORS[d], marker=MARKERS[d],
                    ls="none", ms=3.5, mew=0.5, mfc="white", capsize=1.5,
                    elinewidth=0.6, label=rf"$d={d}$")
        xs = np.linspace(0.065, 0.115, 120)
        ax.plot(xs, [eps_cnot(s, d, A_fit) for s in xs],
                color=COLORS[d], lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_title(r"(c) CNOT: $8p+2\,{\times}$bulk", fontsize=9)
    style(ax)

    fig.tight_layout()
    out = _os.path.join(FIG, f"theory_vs_sim_1000{TAG}.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-only", action="store_true",
                    help="compute + cache the noise kernel (compute node)")
    ap.add_argument("--plot-only", action="store_true",
                    help="analysis + figure from the cached kernel")
    args = ap.parse_args()
    if not args.plot_only:
        build_noise_map(args)
    if not args.kernel_only:
        analyze_and_plot(args)
