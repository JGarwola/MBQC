"""p=0 pipeline regression for the DUALIZED rebit S, ARCH closure
(S_rebit_dual(..., closure="arch")): the F-target H applies the
half-cell shift to BOTH I/R dual tubes and closes the converted lines
with the bulk arch; the I/R rebit walks back to its HOME columns
(anchors unchanged).

Register (12,6,2): I/R = q0 F-encoded, j = q1 V-encoded; gate =
m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch"). Readouts
are the membership-verified config-selective images
(verification/rebit_s_dual_arch_composite.py) on the HOME posts:

  run A' (in X, out ["Z","X"]): q_a = Zbar ring@lower HOME hole,
      q_j = Xbar ring@B                  -> BOTH det0 expected.
  run B' (in Z, out ["X","X"]): q_a = img(Za) = Xbar_j(ring@A) (x)
      Xbar_a(home chain)                 -> q_a det0 expected;
      q_j's readout is an honest COIN (Zbar_j is YY-class).
  honesty: run A' bases with Z input -> q_a must coin.

--d 6 9 12 runs the rescaled gate instead (diagnostics/ft/s_clearance.py,
S_FT; padded lattice, Id layers before and after).
"""
# --- repo path setup ------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "verification"),
           _os.path.join(REPO_ROOT, "diagnostics", "ft"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------
import sys, types, io, contextlib
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc

S1, S2, SHOTS = 12, 6, 8
D = None                        # set by --d: the rescaled gate
# noise 0 samples with Aer, which needs ~50 GB at d = 12. Noise 1e-12 samples
# with Stim instead, with no flips in practice and the decoder still skipped.
NV = 0.0


def model():
    if D is not None:
        from s_clearance import ft_model
        return ft_model(D)
    m = mbqc.MBQC_3D_cluster_state(S1, S2, 2)
    m.layer = 0
    m.qubit_basis = ["F", "V"]
    m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch")
    return m


def run(tag, inb, outb):
    buf = io.StringIO()
    m = model()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=m.s1, s2=m.s2, N=2, MBQC_model=m,
            noise_variance=NV, noise_type="physical", shots=SHOTS,
            input_logical_basis=inb, output_logical_basis=outb,
            verbose=False)
    e0 = [r["logical_outcomes"][0]["error"] for r in res]
    e1 = [r["logical_outcomes"][1]["error"] for r in res]
    warn = buf.getvalue().count("could not be closed")
    print(f"[{tag}] in={inb} out={outb}: "
          f"q_a errs {sum(e0)}/{len(e0)}, q_j errs {sum(e1)}/{len(e1)}, "
          f"closure warnings {warn}")
    return e0, e1, warn


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=None)
    D = ap.parse_args().d
    if D is not None:
        NV = 1e-12
        from s_clearance import check
        fails = check(model())[1]
        if fails:
            sys.exit(f"d={D}: geometry fails s_clearance.py, not running: {fails}")
        print(f"rescaled S, d={D}")
    ok = True
    ea, ej, w = run("run A'", "X", ["Z", "X"])
    a_ok = all(e == 0 for e in ea) and w == 0
    j_ok = all(e == 0 for e in ej)
    print(f"   A': q_a {'det0' if a_ok else 'NOT det0'}; "
          f"q_j {'det0' if j_ok else 'NOT det0'}")
    ok &= a_ok and j_ok

    # run B': q_j's X readout is not stabilized in the (Z,Z) config —
    # honest coin + 1 closure warning expected; only q_a is scored.
    ea, ej, w = run("run B'", "Z", ["X", "X"])
    a_ok = all(e == 0 for e in ea)
    coin_j = 0 < sum(ej) < len(ej)
    print(f"   B': q_a {'det0' if a_ok else 'NOT det0'}; "
          f"q_j coin={'yes' if coin_j else 'NO (suspicious)'} "
          f"(honest closure warning expected)")
    ok &= a_ok

    ea, ej, w = run("honesty (A' bases, Z input)", "Z", ["Z", "X"])
    coin_a = 0 < sum(ea) < len(ea)
    print(f"   honesty: q_a coin={'yes' if coin_a else 'NO (DISHONEST?)'}")
    ok &= coin_a

    print("ALL PASS (signs: see det values above)" if ok
          else "FAILURES PRESENT")
