"""Chunk worker for the noisy benchmark of the fault-tolerant dual rebit S.

One chunk of shots for (case, d, sigma_0), GKP noise (v2 model, Stim
sampling). The gate is S_rebit_dual(closure="arch") with the settings of
diagnostics/ft/s_clearance.S_FT, whose exact distance equals the memory's
(2, 3, 4 at d = 6, 9, 12). Register: q0 = I/R rebit (dual), q1 = j (primal).
  S_A    run A' (in X, out [Z, X]): both qubits scored
  S_B    run B' (in Z, out [X, X]): the I/R qubit only (j's Zbar is not a
         product there, an honest coin with one closure warning per shot)
  M_XX, M_ZZ  N = 2 memory with the gate's depth on the same padded lattice
Every record keeps both qubits' error counts and the joint count, so the
aggregator scores S_B and M_ZZ on q0 alone and S_A and M_XX jointly. The
gate is refused if s_clearance fails it. Idempotent: an existing chunk file
is skipped.

Usage:
    python3 sweeps/sft_worker.py --case S_A --d 12 --p 0.08 --shots 1000 \
        --chunk 0 --out-dir results/sft_v2
"""
# --- repo path setup ------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "diagnostics", "ft"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import argparse, contextlib, io, json, os, resource, sys, time, types

fake = types.ModuleType("quimb"); fake.measure = lambda *a, **kw: None
sys.modules.setdefault("quimb", fake)

import s_clearance
from utils.checks import code_hash
from utils.cluster_model import MBQC_3D_cluster_state
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.pipeline import run_error_corrected

# case -> (input basis, output bases)
CASES = {"S_A": ("X", ["Z", "X"]), "S_B": ("Z", ["X", "X"]),
         "M_XX": ("X", "X"), "M_ZZ": ("Z", "Z")}


def build(case, d):
    gate = s_clearance.ft_model(d)          # also sets MBQC_HOLE_PAD
    if case.startswith("S"):
        fails = s_clearance.check(gate)[1]
        if fails:
            sys.exit(f"geometry fails s_clearance, not running: {fails}")
        return gate
    m = MBQC_3D_cluster_state(gate.s1, gate.s2, 2)
    for _ in range(gate.layer):
        m.Id(0)
    return m


def run_chunk(case, d, sig_0, shots):
    m = build(case, d)
    inb, outb = CASES[case]
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = run_error_corrected(s1=m.s1, s2=m.s2, N=2, MBQC_model=m, noise_variance=sig_0,
                                  noise_type="physical", shots=shots, input_logical_basis=inb,
                                  output_logical_basis=outb, verbose=False)
    e0 = [r["logical_outcomes"][0]["error"] != 0 for r in res]
    e1 = [r["logical_outcomes"][1]["error"] != 0 for r in res]
    return {
        "case": case, "d": d, "sig_0": sig_0, "in": inb,
        "out": "".join(outb) if isinstance(outb, list) else outb,
        "shots": len(e0), "err_q0": sum(e0), "err_q1": sum(e1),
        "ok_joint": sum(1 for a, b in zip(e0, e1) if not a and not b),
        "ok_q0": len(e0) - sum(e0),
        "lattice": [m.s1, m.s2, m.layer], "geometry": s_clearance.S_FT[d],
        "warnings": buf.getvalue().count("could not be closed"),
        "elapsed_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--d", type=int, required=True, choices=sorted(s_clearance.S_FT))
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/sft_v2")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{a.case}_d{a.d}_p{a.p:.5f}_c{a.chunk:02d}.json")
    if os.path.exists(path):
        print(f"skip (exists): {path}", flush=True)
        return
    print(f"{a.case} d={a.d} p={a.p} shots={a.shots} chunk={a.chunk} ...", flush=True)
    payload = run_chunk(a.case, a.d, a.p, a.shots)
    payload.update(chunk=a.chunk, noise_type="physical", noise_model=NOISE_MODEL_VERSION,
                   sampling=SAMPLING, code_hash=code_hash(),
                   max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)
    print(f"  -> joint {payload['ok_joint']}/{payload['shots']} q0 {payload['ok_q0']} "
          f"warn={payload['warnings']} rss={payload['max_rss_mb']:.0f}MB "
          f"({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
