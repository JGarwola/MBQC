"""Pipeline regression for the both-strands dislocation Hadamard.

Checks that `Hadamard_dislocation_bothstrands` decodes end-to-end through
run_error_corrected at p=0. The variant supports N=1 only.

Checks:
  X->Z / Z->X       det0 (the Hadamard dichotomy; home-column readout.
                    The both-strands braid-back sign is +1, so pipeline.py
                    applies no sign fold for this variant.)
  X->X / Z->Z       honesty coins (a "pass" would be a tautology)
  z_c / post depth  the sign constant must persist
  capped jog path   the conjugate axis MUST NOT be deterministic
  d=9               generalized template (dy=3, y_L=yhi+1=7)
The same checks are repeated for closure="arch".

Run:  python3 verification/_dbg_hbothstrands_pipeline.py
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


def build_model(pre_layers=2, post_layers=1, s1=6, s2=6, cap_arc=False,
                closure="core"):
    m = mbqc.MBQC_3D_cluster_state(s1, s2, 1)
    for _ in range(pre_layers):
        m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    for _ in range(post_layers):
        m.Id(0)
    if cap_arc:
        zc = m._dislocation["z_c"]
        zcap = zc + 0.5 if closure == "core" else zc + 2.5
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
    print("BOTH-STRANDS DISLOCATION-H PIPELINE VALIDATION (p=0, d=6)")
    print("=" * 76)

    print("\n-- The Hadamard dichotomy (Id; Hbs; Id) --")
    e, w = run(build_model(), "X", "Z"); ok &= check("X->Z (Zbar at home chain)", e, w, "det0")
    e, w = run(build_model(), "Z", "X"); ok &= check("Z->X (home star, +1 sign)", e, w, "det0")

    print("\n-- Honesty controls (must coin-flip) --")
    e, w = run(build_model(), "X", "X"); ok &= check("X->X", e, w, "coin")
    e, w = run(build_model(), "Z", "Z"); ok &= check("Z->Z", e, w, "coin")

    print("\n-- Sign/geometry robustness (constant must persist) --")
    e, w = run(build_model(pre_layers=3), "X", "Z"); ok &= check("z_c=3:  X->Z", e, w, "det0")
    e, w = run(build_model(pre_layers=3), "Z", "X"); ok &= check("z_c=3:  Z->X", e, w, "det0")
    e, w = run(build_model(post_layers=3), "X", "Z"); ok &= check("post=3: X->Z (non-terminal)", e, w, "det0")
    e, w = run(build_model(post_layers=3), "Z", "X"); ok &= check("post=3: Z->X", e, w, "det0")

    print("\n-- Decoherence control (capped arc: no jog path) --")
    e, w = run(build_model(cap_arc=True), "X", "Z")
    print(f"  capped: X->Z (reprep channel; informational) "
          f"{[r[0] for r in e]} warn={w}")
    e, w = run(build_model(cap_arc=True), "Z", "X")
    ok &= check("capped: Z->X must NOT be det0", e, w, "coin")

    print("\n-- d-scaling (dy=3 template, y_L=yhi+1) --")
    e, w = run(build_model(s2=9), "X", "Z", s2=9, shots=6)
    ok &= check("d=9: X->Z", e, w, "det0")
    e, w = run(build_model(s2=9), "Z", "X", s2=9, shots=6)
    ok &= check("d=9: Z->X", e, w, "det0")

    print("\n-- ARCH closure (closure='arch': bulk pair annihilation) --")
    e, w = run(build_model(closure="arch"), "X", "Z")
    ok &= check("arch: X->Z", e, w, "det0")
    e, w = run(build_model(closure="arch"), "Z", "X")
    ok &= check("arch: Z->X", e, w, "det0")
    e, w = run(build_model(closure="arch"), "X", "X")
    ok &= check("arch: X->X honesty", e, w, "coin")
    e, w = run(build_model(closure="arch"), "Z", "Z")
    ok &= check("arch: Z->Z honesty", e, w, "coin")
    e, w = run(build_model(closure="arch", cap_arc=True), "Z", "X")
    ok &= check("arch capped: Z->X must NOT be det0", e, w, "coin")
    e, w = run(build_model(closure="arch", s2=9), "X", "Z", s2=9, shots=6)
    ok &= check("arch d=9: X->Z", e, w, "det0")
    e, w = run(build_model(closure="arch", s2=9), "Z", "X", s2=9, shots=6)
    ok &= check("arch d=9: Z->X", e, w, "det0")

    print("\n" + "=" * 76)
    print("OVERALL: " + ("ALL PASS" if ok else "FAILURES PRESENT"))
    print("=" * 76)
