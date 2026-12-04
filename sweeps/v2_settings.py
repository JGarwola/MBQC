"""Analysis settings for the corrected (v2) noise-model data.

Fit windows follow rules that were fixed before the data were analysed.
A window holds the sigma_0 values at which the logical
error of every distance lies in a given band, so no window is tuned by hand.
``window`` and ``window_sigs`` apply a rule to the data.  The figure
settings at the end are presentational and enter no fit.

Used by the analysis scripts when MBQC_RESULTS_TAG=_v2.
"""
TAG = "_v2"

FIT_ERR = (0.02, 0.30)        # finite-size ansatz fits (memory, CNOT, AR family)
SEP_ERR = (0.005, 0.45)       # loss-of-separation crossings
OVERHEAD_ERR = (0.002, 0.30)  # sub-threshold overhead fit, below sigma_th only
ANSATZ_P0 = 0.08              # initial sigma_th guess for the ansatz fit


def window_sigs(points, lo, hi, below=None):
    """The sigma_0 values at which every distance has a logical error
    1 - ok/n in [lo, hi] (and sigma_0 < ``below``, if given).
    ``points`` maps (d, sigma_0) -> (ok, shots)."""
    ds = {d for d, _ in points}
    sigs = sorted({s for _, s in points if all((d, s) in points for d in ds)})
    return [s for s in sigs
            if (below is None or s < below)
            and all(lo <= 1 - points[(d, s)][0] / points[(d, s)][1] <= hi for d in ds)]


def window(points, lo, hi):
    """(first, last) sigma_0 of ``window_sigs``."""
    sigs = window_sigs(points, lo, hi)
    if not sigs:
        raise ValueError(f"no sigma_0 has every logical error in [{lo}, {hi}]")
    return sigs[0], sigs[-1]


# figures (set after looking at the data; no fit uses them)
AR_GRID = (0.0500, 0.1000)    # sigma_0 range aggregated for the AR family
ZOOM_MAX = 0.075
LAYER_SLICES = [0.065, 0.075, 0.080, 0.090]
OVERHEAD_CURVES = (0.045, 0.050, 0.060, 0.065)
OVERHEAD_HEADLINES = (0.045, 0.060)


_HASHES = set()


def check_provenance(j, path):
    """Refuse a v2 chunk with uncorrelated sampling or a missing or mixed
    code_hash, as sweeps/v2_aggregate.chunks() does. The workers skip chunks
    already on disk whatever their hash, so after a code change new and old
    chunks can sit side by side and a fit would silently combine them."""
    if j.get("sampling") != "correlated":
        raise SystemExit(f"{path}: sampled without correlations (sampling={j.get('sampling')!r})")
    if not j.get("code_hash"):
        raise SystemExit(f"{path}: no code_hash")
    _HASHES.add(j["code_hash"])
    if len(_HASHES) > 1:
        raise SystemExit(f"{path}: chunks from different code versions {sorted(_HASHES)}")
