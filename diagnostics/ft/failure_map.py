"""Where do the CNOT_ft benchmark failures happen?

One 1-shot capture gives the decoding problem of a run at sigma_0 (check
matrix, MWPM weights, readouts). Shots are then sampled outside the
pipeline: the v2 readout flips exactly (correlated, utils/noise_model.
sample_readout_flips), and for comparison independent flips with the same
marginal rates. Each shot is decoded with the pipeline's matcher. Reported:
the per-qubit failure rates for both samplings, and for the failed shots
the residual (flips + correction) as histograms over z and over x, per
failed shot, against the same histograms of the passed shots. A failure
source shows up as an excess of residual at one place.

Usage: python diagnostics/ft/failure_map.py --case cnot --basis Z --d 9 --p 0.075 --shots 2000
"""
import argparse
import contextlib
import io
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import pymatching  # noqa: E402

import cnot_ft  # noqa: E402
from clearance import check  # noqa: E402
from utils.noise_model import measurement_error_rates, readout_map, sample_readout_flips  # noqa: E402
from utils.pipeline import run_error_corrected  # noqa: E402


def capture(m, basis, sig):
    m._capture_decoder = True
    with contextlib.redirect_stdout(io.StringIO()):
        run_error_corrected(s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=sig,
                            noise_type="physical", shots=1, input_logical_basis=basis,
                            output_logical_basis=basis)
    return m._decoder


def decode(D, flips_nodes):
    """Per-shot logical errors (shots x N) and residual node lists."""
    H, ref, ev, ro = D["H"], D["ref_outcomes"], D["evaluate"], D["readouts"]
    matcher = pymatching.Matching.from_check_matrix(H, weights=D["weights"])
    want = [ev(ro[i][0], ref, ref)[0] for i in range(len(ro))]
    errs, residuals = [], []
    for nodes in flips_nodes:
        b = ref.copy()
        b[nodes] ^= 1
        corr = matcher.decode((H @ (b ^ ref)) % 2)
        bc = b ^ corr
        errs.append([ev(ro[i][0], b, bc)[0] != want[i] for i in range(len(ro))])
        residuals.append(np.flatnonzero((bc ^ ref)[: len(ref)]))
    return np.array(errs), residuals


def hist(D, residuals, axis):
    pos = D["G"].nodes
    c = Counter()
    for r in residuals:
        for v in r:
            if v in pos:
                c[int(np.floor(pos[v]["pos"][axis]))] += 1
    n = max(len(residuals), 1)
    return {k: c[k] / n for k in sorted(c)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["cnot", "mem"], default="cnot")
    ap.add_argument("--basis", choices=["X", "Z"], default="Z")
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--p", type=float, default=0.075)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pad", type=int, nargs=2, default=None,
                    help="override FT_LATTICE's (px, py), e.g. to move the boundaries away")
    a = ap.parse_args()
    if a.pad:
        cnot_ft.FT_LATTICE[a.d] = dict(cnot_ft.FT_LATTICE[a.d], pad=tuple(a.pad))
    m = cnot_ft.ft_model(a.d, a.case)
    if a.case == "cnot":
        fails = check(m, min(2 * a.d // 3 - a.d // 3, 4))[2]
        if fails:
            sys.exit(f"geometry fails the clearance check, not running: {fails}")
    D = capture(m, a.basis, a.p)
    noisy = [(q, th) for q, th in D["pattern"] if q not in D["noiseless"]]
    nodes = np.array([q for q, _ in noisy])
    rng = np.random.default_rng(a.seed)
    A, ells = readout_map(D["G"], noisy)
    F = sample_readout_flips(A, ells, a.p, a.shots, rng=rng)
    rates = measurement_error_rates(D["G"], a.p, noisy)
    pr = np.array([rates[q] for q in nodes])
    Fi = rng.random((a.shots, len(nodes))) < pr
    tag = (f"{a.case} {a.basis}->{a.basis} d={a.d} sig={a.p} pad={cnot_ft.PAD} "
           f"({m.s1}x{m.s2}x{m.layer})")
    for name, flips in (("correlated", F), ("independent", Fi)):
        errs, res = decode(D, [nodes[row] for row in flips])
        n = len(errs)
        print(f"{tag} {name}: q0 err {errs[:, 0].mean():.4f}, q1 err {errs[:, 1].mean():.4f}, "
              f"joint ok {(~errs.any(1)).mean():.4f}  (n = {n})", flush=True)
        if name != "correlated":
            continue
        for i in range(errs.shape[1]):
            bad = [r for r, e in zip(res, errs[:, i]) if e]
            good = [r for r, e in zip(res, errs.any(1)) if not e]
            if not bad:
                continue
            for axis, lab in ((2, "z"), (0, "x"), (1, "y")):
                hb, hg = hist(D, bad, axis), hist(D, good, axis)
                ex = {k: round(hb.get(k, 0) - hg.get(k, 0), 2) for k in sorted(set(hb) | set(hg))}
                print(f"  q{i} failed ({len(bad)}): excess residual per shot over {lab}: {ex}",
                      flush=True)
