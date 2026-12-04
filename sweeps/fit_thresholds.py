"""Quantitative threshold estimates from the 1000-shot GKP sweeps.

Two estimators, both with binomial-bootstrap confidence intervals:

1. Pairwise-crossing (memory, CNOT joint, HxH ctrl): for distance pairs
   (6,12), (6,15), (9,15), scan sigma upward and find where the success
   difference D = S_high - S_low first drops to zero after being
   significantly positive (the sub-threshold separation is lost); linear
   interpolation to D = 0. Pairs are combined by inverse-variance
   weighting over the bootstrap. This is a *loss-of-separation* threshold:
   with a d-independent readout floor the curves converge rather than
   cross sharply, so it upper-bounds the asymptotic crossing.

2. Inversion onset (disloc-H XZ/ZX, HxH): for each sigma, the weighted
   linear slope of S vs ell = floor(d/3); the effective threshold is the
   sigma where slope(sigma) crosses zero, gated on the inversion being
   statistically significant (slope + 2 SE < 0) and persistent (next
   point also significantly negative or last point).

Writes results/threshold_fits.json and prints a summary table.
"""
import os as _os
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

import json, glob, collections
import numpy as np

# MBQC_RESULTS_TAG="_v2": fit the corrected-noise-model (v2) data instead,
# with the window rules of sweeps/v2_settings.py
TAG = _os.environ.get("MBQC_RESULTS_TAG", "")
ANSATZ_P0 = 0.11
if TAG:
    import sys as _sys
    _sys.path.insert(0, _os.path.join(REPO_ROOT, "sweeps"))
    import v2_settings as V2
    ANSATZ_P0 = V2.ANSATZ_P0

RNG = np.random.default_rng(20260712)
N_BOOT = 1000
DS = (6, 9, 12, 15)


def load(pattern, keyf, okf, shotsf):
    tab = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(_os.path.join(REPO_ROOT, pattern)):
        j = json.load(open(f))
        if (j.get("noise_model") == "v2") != bool(TAG):
            continue                  # chunk of the other noise model
        if TAG:
            import v2_settings
            v2_settings.check_provenance(j, f)
        k = keyf(j)
        if k is None:
            continue
        tab[k][0] += okf(j)
        tab[k][1] += shotsf(j)
    return {k: (ok, n) for k, (ok, n) in tab.items()}


def _sigma_grid(points, lo, hi):
    return sorted({s for (_, s) in points
                   if lo <= s <= hi and all((d, s) in points for d in DS)})


def crossing_pairs(points, lo, hi, pairs=((6, 12), (6, 15), (9, 15))):
    sigs = _sigma_grid(points, lo, hi)

    def one(p_of, dl, dh):
        prev_pos = False
        for i in range(len(sigs)):
            D = p_of(dh, sigs[i]) - p_of(dl, sigs[i])
            SE = np.sqrt(p_of(dh, sigs[i]) * (1 - p_of(dh, sigs[i]))
                         / points[(dh, sigs[i])][1]
                         + p_of(dl, sigs[i]) * (1 - p_of(dl, sigs[i]))
                         / points[(dl, sigs[i])][1])
            if D > 2 * SE:
                prev_pos = True
            elif prev_pos and D <= SE:
                # linear zero crossing of D, kept inside [sigs[i-1], sigs[i]]
                Dp = p_of(dh, sigs[i - 1]) - p_of(dl, sigs[i - 1])
                frac = min(Dp / (Dp - D), 1.0) if Dp > D else 1.0
                return sigs[i - 1] + (sigs[i] - sigs[i - 1]) * frac
        return np.nan

    def p_hat(d, s):
        ok, n = points[(d, s)]
        return ok / n

    est = {f"{dl}-{dh}": one(p_hat, dl, dh) for dl, dh in pairs}

    boots = {k: [] for k in est}
    for _ in range(N_BOOT):
        cache = {}

        def p_b(d, s):
            if (d, s) not in cache:
                ok, n = points[(d, s)]
                cache[(d, s)] = RNG.binomial(n, ok / n) / n
            return cache[(d, s)]

        for dl, dh in pairs:
            v = one(p_b, dl, dh)
            if np.isfinite(v):
                boots[f"{dl}-{dh}"].append(v)

    # point estimate and interval from the same pairs: those whose data
    # curves cross inside the window (all pairs if none does)
    used = [k for k, v in est.items() if np.isfinite(v)] or list(est)
    pooled = np.array([v for k in used for v in boots[k]])
    if len(pooled) == 0:
        pooled = np.array([np.nan])
    point = np.nanmean([est[k] for k in used])
    if not np.isfinite(point):        # data curves never met inside window
        point = np.median(pooled)     # bootstrap-median fallback
    return dict(sigma_th=float(point),
                per_pair={k: (float(v) if np.isfinite(v) else None)
                          for k, v in est.items()},
                ci16=float(np.percentile(pooled, 16)),
                ci84=float(np.percentile(pooled, 84)),
                n_boot_ok=int(len(pooled)))


def inversion_onset(points, lo, hi):
    sigs = _sigma_grid(points, lo, hi)

    def slope_se(s, sample=False):
        ell = np.floor(np.array(DS) / 3.0)
        ok = np.array([points[(d, s)][0] for d in DS], float)
        n = np.array([points[(d, s)][1] for d in DS], float)
        p = ok / n
        if sample:
            p = RNG.binomial(n.astype(int), p) / n
        var = np.maximum(p * (1 - p), 1e-4) / n
        w = 1.0 / var
        W = np.sum(w); mx = np.sum(w * ell) / W
        Sxx = np.sum(w * (ell - mx) ** 2)
        sl = np.sum(w * (ell - mx) * (p - np.sum(w * p) / W)) / Sxx
        return sl, np.sqrt(1.0 / Sxx)

    def maxd_p(s, ):
        ok, n = points[(15, s)]
        return ok / n

    def onset(sample=False):
        sl = [slope_se(s, sample) for s in sigs]
        for i, (b, se) in enumerate(sl):
            if maxd_p(sigs[i]) > 0.985:      # deterministic plateau: no signal
                continue
            persist = (i == len(sl) - 1) or (sl[i + 1][0] + 2 * sl[i + 1][1] < 0)
            if b + 2 * se < 0 and persist:
                if i == 0:
                    return sigs[0]
                bp = sl[i - 1][0]
                if bp <= 0:
                    return sigs[i - 1]
                return sigs[i - 1] + (sigs[i] - sigs[i - 1]) * bp / (bp - b)
        return np.nan

    est = onset()
    boots = np.array([v for v in (onset(True) for _ in range(N_BOOT))
                      if np.isfinite(v)])
    return dict(sigma_eff=float(est),
                ci16=float(np.percentile(boots, 16)),
                ci84=float(np.percentile(boots, 84)),
                n_boot_ok=int(len(boots)))


def ansatz_fit(points, lo, hi):
    """Finite-size scaling ansatz S = A + B x + C x^2, x=(sig-sig_th)*ell,
    fitted on the pre-floor window (nu fixed to 1: it is not identifiable
    on this grid). Primary estimator for memory/CNOT."""
    from scipy.optimize import curve_fit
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
                            p0=(ANSATZ_P0, 0.8, -2, -3), maxfev=20000)
        return popt[0]

    est = fit(ok / n)
    boots = []
    for _ in range(N_BOOT):
        try:
            boots.append(fit(RNG.binomial(n.astype(int), ok / n) / n))
        except Exception:
            pass
    b = np.array(boots)
    return dict(sigma_th=float(est), ci16=float(np.percentile(b, 16)),
                ci84=float(np.percentile(b, 84)), n_boot_ok=len(b),
                window=[lo, hi])


def main_v2():
    out = {}
    mem = load(f'results/mem_1000{TAG}/*.json', lambda j: (j['d'], j['sig_0']),
               lambda j: j['n_ok'], lambda j: j['shots'])
    out['memory_L10'] = ansatz_fit(mem, *V2.window(mem, *V2.FIT_ERR))
    out['memory_L10_separation'] = crossing_pairs(mem, *V2.window(mem, *V2.SEP_ERR))
    cnot = load(f'results/cnot_1000{TAG}/*.json', lambda j: (j['d'], j['sig_0']),
                lambda j: j['n00'], lambda j: j['shots'])
    out['cnot_joint'] = ansatz_fit(cnot, *V2.window(cnot, *V2.FIT_ERR))
    out['cnot_joint_separation'] = crossing_pairs(cnot, *V2.window(cnot, *V2.SEP_ERR))
    return out


def main():
    if TAG:
        out = main_v2()
        with open(_os.path.join(REPO_ROOT, f'results/threshold_fits{TAG}.json'), 'w') as f:
            json.dump(out, f, indent=1)
        for k, v in out.items():
            print(f"{k:24s} sigma_th  = {v['sigma_th']:.4f} "
                  f"[{v['ci16']:.4f}, {v['ci84']:.4f}] "
                  f"pairs={v.get('per_pair', '-')} (boot {v['n_boot_ok']})")
        return
    out = {}
    mem = load('results/mem_1000/*.json', lambda j: (j['d'], j['sig_0']),
               lambda j: j['n_ok'], lambda j: j['shots'])
    out['memory_L10'] = ansatz_fit(mem, 0.085, 0.115)
    out['memory_L10_separation'] = crossing_pairs(mem, 0.085, 0.13)

    cnot = load('results/cnot_1000/*.json', lambda j: (j['d'], j['sig_0']),
                lambda j: j['n00'], lambda j: j['shots'])
    out['cnot_joint'] = ansatz_fit(cnot, 0.085, 0.115)
    out['cnot_joint_separation'] = crossing_pairs(cnot, 0.085, 0.15)

    def h_load(kind, axis):
        return load('results/disloc_h_1000/chunks/*.json',
                    lambda j: ((j['d'], j['sig_0'])
                               if j['kind'] == kind and j['axis'] == axis
                               else None),
                    lambda j: j['successes'], lambda j: j['shots'])

    out['h_xz_inversion'] = inversion_onset(h_load('H', 'XZ'), 0.055, 0.12)
    out['h_zx_inversion'] = inversion_onset(h_load('H', 'ZX'), 0.055, 0.12)

    hh = load('results/hh_identity_1000/chunks/*.json',
              lambda j: ((j['d'], j['sig_0']) if j['kind'] == 'HH' else None),
              lambda j: j['successes'], lambda j: j['shots'])
    out['hh_inversion'] = inversion_onset(hh, 0.055, 0.12)
    hhc = load('results/hh_identity_1000/chunks/*.json',
               lambda j: ((j['d'], j['sig_0']) if j['kind'] == 'ctrl' else None),
               lambda j: j['successes'], lambda j: j['shots'])
    out['hh_ctrl_crossing'] = crossing_pairs(hhc, 0.085, 0.12)

    with open(_os.path.join(REPO_ROOT, 'results/threshold_fits.json'), 'w') as f:
        json.dump(out, f, indent=1)

    for k, v in out.items():
        if 'sigma_th' in v:
            print(f"{k:24s} sigma_th  = {v['sigma_th']:.4f} "
                  f"[{v['ci16']:.4f}, {v['ci84']:.4f}] "
                  f"pairs={v.get('per_pair', '-')} (boot {v['n_boot_ok']})")
        else:
            print(f"{k:20s} sigma_eff = {v['sigma_eff']:.4f} "
                  f"[{v['ci16']:.4f}, {v['ci84']:.4f}] (boot {v['n_boot_ok']})")


if __name__ == '__main__':
    main()
