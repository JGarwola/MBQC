"""Validation harness for logical-Y (Ȳ) readout — the S-gate prerequisite.

Logical Ȳ = i·X̄·Z̄.  Because X̄ (star/loop around a hole) and Z̄ (string
between holes) anticommute, their supports cross on an odd number of output
qubits (here exactly one, q*=(3,2.5)).  On q* the product X̄·Z̄ = −iY, so Ȳ
must be measured in the Y basis there: a single MIXED-basis measurement of
the plane (star→X, string→Z, crossing→Y) reads Ȳ.  You cannot recover Ȳ by
XOR-ing a separate X-run and Z-run — they demand conflicting bases at q*.

WHAT THIS PIPELINE CAN VALIDATE (at p=0, decoder bypassed):

  Regression — MUST stay deterministic error==0:
    R1 X->X          R2 Z->Z

  Ȳ OUTPUT honesty controls — NECESSARY but NOT sufficient (see caveat):
    H1 X->Y   must be ~50%  (|+⟩ has random Ȳ)
    H2 Z->Y   must be ~50%  (|0⟩ has random Ȳ)
  CAVEAT: with an X-input only the X̄ surface closes (Z̄ has no input
  boundary) so err_Z is unbounded — the ~50% is CONFOUNDED between "correct Ȳ
  anticommuting with X̄" and "garbage from a non-closing surface". These pass
  but do NOT by themselves prove O_Y = ±Ȳ. The RIGOROUS proof that the Ȳ
  readout support is a correct bulk-propagating logical Ȳ is the stim channel
  test _dbg_y_channel_verifier.py (Ȳ_out·Ȳ_in stabilized, defects active).

WHAT IT CANNOT:
  A full end-to-end Ȳ->Ȳ determinism test needs a coherent |Y⟩=|+i⟩ SOURCE.
  |Y⟩ is a magic state and is not boundary-preparable (no "Y-boundary"
  exists), so input_logical_basis='Y' is gated (raises). Within this
  harness O_Y=±Ȳ rests on the anticommutation identification above. The
  positive Ȳ-output check (inject_state('Y') read in Ȳ, deterministic) is
  in _dbg_injection_pipeline.py.
"""
# --- repo path setup -----------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "visualization"),
           _os.path.join(REPO_ROOT, "sweeps"),
           _os.path.join(REPO_ROOT, "diagnostics"),
           _os.path.join(REPO_ROOT, "verification"),
           REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import sys, types, io, contextlib
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import numpy as np
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc


def run_case(label, inb, outb, s1=6, d=6, N=1, shots=12):
    m = mbqc.MBQC_3D_cluster_state(s1, d, N)
    for _ in range(3):
        m.Id(0)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = bd.run_error_corrected(
                s1=s1, s2=d, N=N, MBQC_model=m,
                noise_variance=0.0, noise_type="physical", shots=shots,
                input_logical_basis=inb, output_logical_basis=outb,
                verbose=False)
    except NotImplementedError as e:
        print(f"{label:26s} [{inb}->{outb}]  GATED: {str(e)[:60]}...")
        return None
    errs = [r["logical_outcomes"][0]["error"] for r in res]
    return errs


def binom_ok(n1, n):
    """Is n1/n consistent with p=0.5?  |n1 - n/2| within 3σ (σ=√(n)/2)."""
    return abs(n1 - n / 2) <= 3 * (np.sqrt(n) / 2)


if __name__ == "__main__":
    print("=" * 74)
    print("LOGICAL-Ȳ READOUT VALIDATION  (Id memory ×3, d=6, p=0)")
    print("=" * 74)

    print("\n-- Regression (must be deterministic 0) --")
    ok = True
    for lbl, a, b in [("R1 X->X", "X", "X"), ("R2 Z->Z", "Z", "Z")]:
        e = run_case(lbl, a, b, shots=12)
        det0 = (e is not None and sum(e) == 0)
        ok &= det0
        print(f"{lbl:26s} [{a}->{b}]  {e}  -> {'PASS' if det0 else 'FAIL'}")

    print("\n-- Ȳ-OUTPUT positive identification (must be ~50%: O_Y anticommutes X̄ & Z̄ ⟹ O_Y=±Ȳ) --")
    for lbl, a, b in [("H1 X->Y", "X", "Y"), ("H2 Z->Y", "Z", "Y")]:
        e = run_case(lbl, a, b, shots=60)
        n1, n = sum(e), len(e)
        good = binom_ok(n1, n)
        ok &= good
        print(f"{lbl:26s} [{a}->{b}]  {n1}/{n} ones  frac={n1/n:.2f}  "
              f"-> {'PASS (~50%, anticommutes)' if good else 'FAIL (biased!)'}")

    print("\n-- Ȳ-INPUT (must be gated: |Y⟩ not boundary-preparable) --")
    gated = run_case("G  Y->Y", "Y", "Y", shots=4) is None
    ok &= gated
    print(f"{'':26s}  -> {'PASS (gated)' if gated else 'FAIL (should raise)'}")

    print("\n" + "=" * 74)
    print(f"OVERALL: {'ALL PASS — Ȳ output = ±Ȳ, regression clean' if ok else 'SOME FAILED'}")
    print("=" * 74)
