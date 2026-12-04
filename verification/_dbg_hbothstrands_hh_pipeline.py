"""Pipeline regression for the stacked both-strands dislocation Hadamard.

Checks that H·H = Id decodes end-to-end through run_error_corrected at
p=0. Two `Hadamard_dislocation_bothstrands` calls are stacked on one
model with the same closure.

Check structure (the identity dichotomy, conjugate to the single-H test):
  X->X / Z->Z       det0 (coherent identity; standard home-pair readout,
                    NO byproduct fold. The both-strands braid-back sign is
                    +1 per gate, so the stacked byproduct is trivial.
                    pipeline.py gates the midline Ȳ fold on the variant.)
  X->Z / Z->X       honesty coins (a "pass" would be a tautology)
  z_c robustness    the identity must persist at deeper cut placements
  gate-2 capped     the closure-capped control must NOT be deterministic
  d=9               generalized template (dy=3, y_L=yhi+1=7)
Both closures ("core" default and "arch") are covered.

Run:  python3 verification/_dbg_hbothstrands_hh_pipeline.py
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


def build_model(pre_layers=2, post_layers=1, s1=6, s2=6, cap_gate2=False,
                closure="core"):
    m = mbqc.MBQC_3D_cluster_state(s1, s2, 1)
    for _ in range(pre_layers):
        m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    for _ in range(post_layers):
        m.Id(0)
    if cap_gate2:
        zc2 = m._dislocation["stack2_yz"][1]
        zcap = zc2 + 0.5 if closure == "core" else zc2 + 2.5
        m._dislocation["tubes"] = [
            t for t in m._dislocation["tubes"]
            if not (np.isclose(t[2], zcap) and np.isclose(t[3], zcap))]
    return m


def run(m, inb, outb, s1=6, s2=6, shots=10):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=s1, s2=s2, N=m.N, MBQC_model=m,
            noise_variance=0.0, noise_type="physical", shots=shots,
            input_logical_basis=inb, output_logical_basis=outb,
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
    print(f"  {label:44s} {col}  warn={warns}  -> "
          f"{'PASS' if ok else 'FAIL'} ({msg})")
    return ok


if __name__ == "__main__":
    ok = True
    print("=" * 76)
    print("STACKED BOTH-STRANDS H·H = Id PIPELINE VALIDATION (p=0)")
    print("=" * 76)

    for cl in ("arch", "core"):
        print(f"\n-- closure='{cl}' identity dichotomy (Id x2; H; H; Id) --")
        e, w = run(build_model(closure=cl), "X", "X")
        ok &= check(f"{cl}: X->X", e, w, "det0")
        e, w = run(build_model(closure=cl), "Z", "Z")
        ok &= check(f"{cl}: Z->Z", e, w, "det0")

    print("\n-- Honesty controls (must coin-flip) --")
    e, w = run(build_model(closure="arch"), "X", "Z")
    ok &= check("arch: X->Z", e, w, "coin")
    e, w = run(build_model(closure="arch"), "Z", "X")
    ok &= check("arch: Z->X", e, w, "coin")

    print("\n-- Cut-placement robustness --")
    e, w = run(build_model(closure="arch", pre_layers=3), "X", "X")
    ok &= check("arch z_c=3: X->X", e, w, "det0")
    e, w = run(build_model(closure="arch", post_layers=3), "Z", "Z")
    ok &= check("arch post=3: Z->Z (non-terminal)", e, w, "det0")

    print("\n-- Decoherence control (gate-2 closure capped) --")
    # The capped gate-2 is the single-gate test's reprep channel composed
    # after a proper H: the X̄-sector entering gate-2 survives CLASSICALLY
    # (single test: capped X->Z is informational det0), so stacked-capped
    # Z->Z (= Z̄_in -> X̄_mid -> classical -> Z̄_out) stays deterministic.
    # The DESTROYED sector is Z̄_mid = X̄_in: X->X must coin.
    e, w = run(build_model(closure="arch", cap_gate2=True), "Z", "Z")
    print(f"  arch capped: Z->Z (reprep chain; informational) "
          f"{[r[0] for r in e]} warn={w}")
    e, w = run(build_model(closure="arch", cap_gate2=True), "X", "X")
    ok &= check("arch capped: X->X must NOT be det0", e, w, "coin")

    print("\n-- d-scaling (dy=3 template, y_L=yhi+1) --")
    e, w = run(build_model(closure="arch", s2=9), "X", "X", s2=9, shots=6)
    ok &= check("arch d=9: X->X", e, w, "det0")
    e, w = run(build_model(closure="arch", s2=9), "Z", "Z", s2=9, shots=6)
    ok &= check("arch d=9: Z->Z", e, w, "det0")

    print("\n" + "=" * 76)
    print("OVERALL: " + ("ALL PASS" if ok else "FAILURES PRESENT"))
    print("=" * 76)
