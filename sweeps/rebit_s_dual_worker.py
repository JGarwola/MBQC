"""Resumable single-(case, sig, chunk) worker for the DUALIZED rebit phase
gate S (`S_rebit_dual`: j PRIMAL/V, I/R DUAL/F) under GKP (`physical`)
noise. Same structure as sweeps/rebit_s_worker.py. The paper uses the arch
closure (cases dA_arch / dB_arch).

Register: q0 = I/R rebit (F), q1 = computational j (V);
`m.qubit_basis=["F","V"]; m.S_rebit_dual(qubits_id=1, ir_qubit_id=0,
closure=...)`. Cases (closure x run):
  dA_disp / dA_arch : run A' (in X, out [Z,X])  -- success = JOINT (q_a AND q_j)
  dB_disp / dB_arch : run B' (in Z, out [X,X])  -- success = q_a ONLY
      (q_j's Z-bar is the YY-class: honest coin + 1 closure warning per
       shot BY DESIGN -- warnings are recorded, not failures)

Usage:
  python3 sweeps/rebit_s_dual_worker.py --case dA_arch --p 0.10 \
      --shots 25 --chunk 3 --out-dir results/rebit_s_dual_check/chunks
"""
# --- repo path setup ------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "sweeps"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------
import sys, types, io, contextlib, time, argparse, json, os
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.checks import code_hash
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc

S1, S2 = 12, 6   # the only stim-verified S template (dy=2 class)

# tag -> (closure, input_basis, output_basis, score_joint)
CASES = {
    "dA_disp": ("displaced", "X", ["Z", "X"], True),
    "dB_disp": ("displaced", "Z", ["X", "X"], False),
    "dA_arch": ("arch",      "X", ["Z", "X"], True),
    "dB_arch": ("arch",      "Z", ["X", "X"], False),
}


def model_dual(closure):
    m = mbqc.MBQC_3D_cluster_state(S1, S2, 2)
    m.layer = 0
    m.qubit_basis = ["F", "V"]
    m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure=closure)
    return m


def run_point(case, sig, shots):
    closure, inb, outb, joint = CASES[case]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=S1, s2=S2, N=2, MBQC_model=model_dual(closure),
            noise_variance=sig, noise_type="physical", shots=shots,
            input_logical_basis=inb, output_logical_basis=outb, verbose=False)
    e0 = [r["logical_outcomes"][0]["error"] for r in res]
    e1 = [r["logical_outcomes"][1]["error"] for r in res]
    n = len(res)
    succ = sum(1 for k in range(n)
               if e0[k] == 0 and (not joint or e1[k] == 0))
    warn = buf.getvalue().count("could not be closed")
    return dict(successes=succ, shots=n, err_q0=sum(e0), err_q1=sum(e1),
                warnings=warn, _in=inb,
                _out="".join(outb) if isinstance(outb, list) else outb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--p", type=float, required=True)      # sig_0
    ap.add_argument("--shots", type=int, default=25)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--out-dir", default="results/rebit_s_dual_check/chunks")
    args = ap.parse_args()

    out_dir = os.path.join(REPO_ROOT, args.out_dir) \
        if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ptag = f"{args.p:.4f}".replace(".", "p")
    fname = f"rsd_{args.case}_p{ptag}_c{args.chunk:03d}.json"
    fpath = os.path.join(out_dir, fname)
    if os.path.exists(fpath):
        print(f"skip (exists): {fname}", flush=True)
        return

    t0 = time.time()
    r = run_point(args.case, args.p, args.shots)
    elapsed = time.time() - t0
    rec = dict(case=args.case, closure=CASES[args.case][0],
               s1=S1, s2=S2, sig_0=args.p, chunk=args.chunk,
               successes=r["successes"], shots=r["shots"],
               err_q0=r["err_q0"], err_q1=r["err_q1"],
               **{"in": r["_in"], "out": r["_out"]},
               warnings=r["warnings"], elapsed_s=round(elapsed, 2),
               noise_type="physical", noise_model=NOISE_MODEL_VERSION, sampling=SAMPLING,
               code_hash=code_hash())
    tmp = fpath + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, fpath)
    print(f"done {fname}: {r['successes']}/{r['shots']} in {elapsed:.1f}s "
          f"({elapsed/max(r['shots'],1):.2f}s/shot, warn={r['warnings']})",
          flush=True)


if __name__ == "__main__":
    main()
