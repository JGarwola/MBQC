"""Canonical pipeline regression for state injection.

Checks that `inject_state` (paper App. A.1 / Fig. 12) decodes end-to-end
through run_error_corrected.

Mechanism under test (stim ground truth: verification/magic_injection.py).
The qubit's defect pair is created as a U with a one-qubit gap q*. The
pair (q*, logical) forms a BELL PAIR, so measuring q* in basis B
teleports the B eigenstate into the logical qubit.

Pipeline conventions under test:
  graph      = connector y-link node REMOVED at z=0 (defect, byte-matching
               the stim tube_columns geometry); q* KEPT
  pattern    = z=0 plane all-X (vacuum creation; input basis must be "X");
               q* measured in the injection basis
  surface    = the injected qubit's z=0 membership row is replaced by q*
               ANCHOR rows: X-inject -> surface contains q*; Z-inject ->
               surface terminates on q*; Y-inject -> both (X·Z = -iY,
               split across the two pieces of the logical-Ȳ readout)
  honesty    = conjugate-axis readouts MUST be ~50% coin flips (an
               eigenstate of B carries no information in any other basis;
               a deterministic result would be a tautological surface —
               the anchors are kept in the solve fallback to prevent it)
  fullU      = complete-U control (q* also removed): vacuum-created |0>,
               Z->det0 / X->coin (the stim case_control("fullU") analog)
  basis="A"  = must raise (non-Clifford; the stabilizer pipeline cannot
               run it — use the error-rate-into-distillation route,
               sweeps/sweep_injection_distill.py)

At p=0 the decoder is bypassed, so determinism is exact.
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


def build_model(basis="X", layers=3, s1=6, s2=6, N=1, full_u=False,
                inject=True):
    m = mbqc.MBQC_3D_cluster_state(s1, s2, N)
    if inject:
        m.inject_state(0, basis)
        if full_u:
            # complete-U control: q* joins the removed connector (the stim
            # case_control("fullU") geometry) — vacuum-created |0>.
            spec = m._injections[0]
            spec["connector"] = spec["connector"] + [spec["punctual"]]
            spec["punctual"] = None
    for _ in range(layers):
        for q in range(N):
            m.Id(q)
    return m


def run(m, outb, s1=6, s2=6, shots=10):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=s1, s2=s2, N=m.N, MBQC_model=m,
            noise_variance=0.0, noise_type="physical", shots=shots,
            input_logical_basis="X", output_logical_basis=outb,
            verbose=False)
    warns = buf.getvalue().count("could not be closed")
    errs = [[r["logical_outcomes"][q]["error"] for q in range(m.N)]
            for r in res]
    return errs, warns


def check(label, errs, warns, expect, qubit=0):
    col = [e[qubit] for e in errs]
    n1, n = sum(col), len(col)
    if expect == "det0":
        ok = (n1 == 0)
        msg = "det0" if ok else f"NOT det0 ({n1}/{n})"
    elif expect == "coin":
        ok = 0 < n1 < n
        msg = f"coin {n1}/{n}" if ok else f"DETERMINISTIC {n1}/{n} (tautology?)"
    else:
        raise ValueError(expect)
    print(f"  {label:46s} {col}  warn={warns}  -> "
          f"{'PASS' if ok else 'FAIL'} ({msg})")
    return ok


if __name__ == "__main__":
    ok = True
    print("=" * 76)
    print("STATE-INJECTION PIPELINE VALIDATION (p=0, d=6)")
    print("=" * 76)

    print("\n-- Clifford injections (own basis det0) --")
    e, w = run(build_model("X"), "X"); ok &= check("inject X -> read Xbar", e, w, "det0")
    e, w = run(build_model("Z"), "Z"); ok &= check("inject Z -> read Zbar", e, w, "det0")
    e, w = run(build_model("Y"), "Y"); ok &= check("inject Y -> read Ybar (S resource)", e, w, "det0")

    print("\n-- Honesty controls (conjugate axes must coin-flip) --")
    e, w = run(build_model("X"), "Z"); ok &= check("inject X -> read Zbar", e, w, "coin")
    e, w = run(build_model("X"), "Y"); ok &= check("inject X -> read Ybar", e, w, "coin")
    e, w = run(build_model("Z"), "X"); ok &= check("inject Z -> read Xbar", e, w, "coin")
    e, w = run(build_model("Y"), "X"); ok &= check("inject Y -> read Xbar", e, w, "coin")
    e, w = run(build_model("Y"), "Z"); ok &= check("inject Y -> read Zbar", e, w, "coin")

    print("\n-- Depth robustness (non-terminal memory after injection) --")
    e, w = run(build_model("X", layers=5), "X"); ok &= check("L=5: inject X -> Xbar", e, w, "det0")
    e, w = run(build_model("Y", layers=5), "Y"); ok &= check("L=5: inject Y -> Ybar", e, w, "det0")

    print("\n-- Controls (stim case_control analogs) --")
    e, w = run(build_model("Z", full_u=True), "Z"); ok &= check("fullU (complete U) -> Zbar (|0>)", e, w, "det0")
    e, w = run(build_model("Z", full_u=True), "X"); ok &= check("fullU -> Xbar", e, w, "coin")
    e, w = run(build_model(inject=False), "X"); ok &= check("nogap (no injection) -> Xbar (|+>)", e, w, "det0")

    print("\n-- N=2 spectator (q0 injected, q1 plain X memory) --")
    m2 = build_model("Z", s1=12, s2=6, N=2)
    e, w = run(m2, ["Z", "X"], s1=12, s2=6)
    ok &= check("q0: inject Z -> Zbar", e, w, "det0", qubit=0)
    ok &= check("q1: spectator X -> Xbar", e, w, "det0", qubit=1)
    m2 = build_model("X", s1=12, s2=6, N=2)
    e, w = run(m2, ["X", "X"], s1=12, s2=6)
    ok &= check("q0: inject X -> Xbar", e, w, "det0", qubit=0)
    ok &= check("q1: spectator X -> Xbar", e, w, "det0", qubit=1)

    print("\n-- basis='A' gate (non-Clifford: must raise) --")
    try:
        run(build_model("A"), "X")
        print("  inject A                                      -> FAIL (no raise)")
        ok = False
    except NotImplementedError as exc:
        print(f"  inject A raises NotImplementedError           -> PASS")

    print("\n" + ("ALL PASS" if ok else "FAILURES PRESENT"))
    sys.exit(0 if ok else 1)
