"""p=0 determinism matrix over logical I/O bases.

Canonical decoder regression. Run it after any change to
utils/build_3d_circuit.py. Every case must PASS except the two
deliberate honesty controls, which MUST fail:
  - case 3 (X->Z basis mismatch) is physically a coin flip. If it
    "passes", the decoder is reading a tautological (input-decoupled)
    surface. This is the identity-bug failure mode, and it is what an
    unguarded representative-coset retry would produce.
  - case 7 (CNOT Z->Z). The braided CNOT physically destroys the Z
    sector by closing and reopening the control tube. A "pass" here
    likewise means a tautological surface slipped in.

For each case the script runs the pipeline at p=0 and reports the
per-shot logical error bits. A working decode path gives error==0 on
every shot. A broken one gives ~random bits. The lattice is small (d=6),
so every case takes seconds. Case 7 takes ~1-3 min in the coset retry
before it honestly fails.

Cases:
  1. Id memory x3,   X->X   (validated control, expect PASS)
  2. Id memory x3,   Z->Z   (Z-basis I/O, expect PASS)
  3. Id memory x3,   X->Z   (honesty control: MUST fail ~50%)
  4. Id;X;Id,        Z->Z   (Xbar flips the Zbar readout. With the
                             frame-tracked convention the pipeline reports
                             error==0 and the user interprets the flip.
                             The marker XOR is gated off.)
  5. Id;Z;Id,        Z->Z
  6. N=2 idle,       Z->Z
  7. N=2 CNOT_compact_legacy, Z->Z  (honesty control: MUST fail. The braid
                             physically destroys the Z sector.)
  8. Id x4 + Hadamard_global_halfcell, X->Z  (the coherent H: |+> -> |0>,
                             read Zbar_D on the dual plane. Main target.)
  9. Id x4 + Hadamard_global_halfcell, Z->X  (|0> -> |+>, read Xbar_D)
 10. N=2 Id x4 + Hadamard_halfcell(0), X->["Z","X"]  (per-qubit H via the
                             regional mesa. Exercises per-qubit output
                             bases and the stepped readout. Expect PASS.)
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


def run_case(label, s1, d, N, build, inb, outb, shots=10):
    m = mbqc.MBQC_3D_cluster_state(s1, d, N)
    build(m)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=s1, s2=d, N=N, MBQC_model=m,
            noise_variance=0.0, noise_type="physical", shots=shots,
            input_logical_basis=inb, output_logical_basis=outb, verbose=False)
    warn = buf.getvalue().count("could not be closed")
    errs = [[r["logical_outcomes"][i]["error"] for i in range(N)] for r in res]
    flat = [e for row in errs for e in row]
    n_bad = sum(flat)
    verdict = "PASS" if n_bad == 0 else f"FAIL ({n_bad}/{len(flat)} err bits)"
    per_qubit = [sum(row[i] for row in errs) for i in range(N)]
    print(f"{label:46s} {inb}->{outb}  warn={warn}  errs_per_qubit={per_qubit}"
          f"  => {verdict}")
    return n_bad == 0


print("=== p=0 determinism matrix (d=6) ===")
run_case("1. Id x3", 6, 6, 1, lambda m: [m.Id(0) for _ in range(3)], "X", "X")
run_case("2. Id x3", 6, 6, 1, lambda m: [m.Id(0) for _ in range(3)], "Z", "Z")
run_case("3. Id x3 (honesty ctrl: MUST fail)", 6, 6, 1,
         lambda m: [m.Id(0) for _ in range(3)], "X", "Z")
run_case("4. Id;X;Id", 6, 6, 1, lambda m: (m.Id(0), m.X(0), m.Id(0)), "Z", "Z")
run_case("5. Id;Z;Id", 6, 6, 1, lambda m: (m.Id(0), m.Z(0), m.Id(0)), "Z", "Z")
run_case("6. N=2 idle", 12, 6, 2, lambda m: [m.Id(0) for _ in range(3)], "Z", "Z")
run_case("7. N=2 CNOT_cl (honesty ctrl: MUST fail)", 12, 6, 2,
         lambda m: (m.Id(0), m.CNOT_compact_legacy(0, 1, rail_gap=1), m.Id(0)),
         "Z", "Z")
run_case("8. Id x4 + halfcell H", 6, 6, 1,
         lambda m: ([m.Id(0) for _ in range(4)], m.Hadamard_global_halfcell()),
         "X", "Z")
run_case("9. Id x4 + halfcell H", 6, 6, 1,
         lambda m: ([m.Id(0) for _ in range(4)], m.Hadamard_global_halfcell()),
         "Z", "X")
run_case("10. N=2 Id x4 + PER-QUBIT H(q0) mixed", 12, 6, 2,
         lambda m: ([m.Id(0) for _ in range(4)], m.Hadamard_halfcell(0)),
         "X", ["Z", "X"])
