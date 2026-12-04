"""GKP smoke test for the DUALIZED rebit S, ARCH closure: sigma_0 in
{0.03, 0.06}, runs A' and B', 10 shots each. Success: run A' = both
qubits err==0; run B' = q_a err==0 (q_j is an honest coin there)."""
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "verification"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, types, io, contextlib
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc

S1, S2, SHOTS = 12, 6, 10


def model():
    m = mbqc.MBQC_3D_cluster_state(S1, S2, 2)
    m.layer = 0
    m.qubit_basis = ["F", "V"]
    m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch")
    return m


for sig in (0.03, 0.06):
    for tag, inb, outb, score_j in (("A'", "X", ["Z", "X"], True),
                                    ("B'", "Z", ["X", "X"], False)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = bd.run_error_corrected(
                s1=S1, s2=S2, N=2, MBQC_model=model(),
                noise_variance=sig, noise_type="physical", shots=SHOTS,
                input_logical_basis=inb, output_logical_basis=outb,
                verbose=False)
        e0 = [r["logical_outcomes"][0]["error"] for r in res]
        e1 = [r["logical_outcomes"][1]["error"] for r in res]
        n = len(res)
        succ = sum(1 for k in range(n)
                   if e0[k] == 0 and (not score_j or e1[k] == 0))
        warn = buf.getvalue().count("could not be closed")
        print(f"sig0={sig} run {tag}: success {succ}/{n} "
              f"(q_a errs {sum(e0)}, q_j errs {sum(e1)}"
              f"{' [scored]' if score_j else ' [coin]'}), warn={warn}",
              flush=True)
