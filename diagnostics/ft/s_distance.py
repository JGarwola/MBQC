"""Exact distance of the rescaled dual rebit S and of its memory controls.

The decoding problem of one run is captured from run_error_corrected and
its distance is Stim's shortest undetected logical error made of single
outcome flips (verification/test_cube_checks.py). The gate is scored in
its two runs: A' (in X, out [Z, X], both qubits) and B' (in Z, out [X, X],
the I/R qubit only; j's Zbar is not a product there). The controls are the
all-primal N = 2 memory with the same number of layers on the same padded
lattice, X->X and Z->Z. Runs only on a geometry that passes s_clearance.py.

Usage: python diagnostics/ft/s_distance.py --d 6 [--runs A B XX ZZ] [--template]
"""
import argparse
import contextlib
import io
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "verification"))
sys.path.insert(0, str(Path(__file__).parent))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

from cnot_diag import describe, distance  # noqa: E402
from s_clearance import check, ft_model, template_model  # noqa: E402
from utils.cluster_model import MBQC_3D_cluster_state  # noqa: E402
from utils.pipeline import run_error_corrected  # noqa: E402

RUNS = {"A": ("X", ["Z", "X"], (0, 1)), "B": ("Z", ["X", "X"], (0,)),
        "XX": ("X", "X", (0, 1)), "ZZ": ("Z", "Z", (0, 1))}


def capture(m, inb, outb):
    m._capture_decoder = True
    with contextlib.redirect_stdout(io.StringIO()):
        run_error_corrected(s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=0.05,
                            noise_type="physical", shots=1, input_logical_basis=inb,
                            output_logical_basis=outb)
    return m._decoder


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--template", action="store_true")
    a = ap.parse_args()
    gate = template_model() if a.template else ft_model(a.d)    # also sets the padding
    tag = "template (12,6)" if a.template else f"d={a.d}"
    if not a.template:
        fails = check(gate)[1]
        if fails:
            sys.exit(f"{tag}: geometry fails s_clearance.py, not running: {fails}")
    L = gate.layer
    for r in a.runs:
        inb, outb, scored = RUNS[r]
        if r in ("A", "B"):
            m = template_model() if a.template else ft_model(a.d)
        else:
            m = MBQC_3D_cluster_state(gate.s1, gate.s2, 2)
            for _ in range(L):
                m.Id(0)
        n, nodes = distance(capture(m, inb, outb), scored)
        D = m._decoder
        print(f"{tag} {gate.s1}x{gate.s2}x{L} {'S run ' + r if r in ('A', 'B') else 'N=2 memory ' + r}: "
              f"distance {n}; minimal error {describe(D, nodes)}", flush=True)
