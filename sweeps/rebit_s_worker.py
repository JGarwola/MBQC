"""Resumable single-(template, case, sig, chunk) worker for the rebit PHASE
gate S (`S_rebit`, paper §4.2.2) under GKP (`physical`) noise. Mirrors
sweeps/sweep_rebit_s.py but chunked so a whole node's cores stay busy on one
xargs queue, and resumable/additive (one JSON per chunk, skipped if present).

The S gate is a TWO-qubit rebit construction: I/R ancilla q0 (V-encoded) +
computational qubit q1 (F-encoded), qubit_basis=["V","F"]. Fidelity is the
JOINT two-qubit success rate. Cases (from sweep_rebit_s.py):
  S_A  : in X, out [Z,X]   (run A: img(X_a) joint Z + img(X_j) X-string)
  S_B  : in Z, out [X,Z]   (run B: img(Z_j) Z-loop + img(Z_a) mixed)
  c_XX : Id x12 memory, X->X   (volume-matched control)
  c_ZZ : Id x12 memory, Z->Z   (volume-matched control)

Template geometry (s1,s2): (12,6) is the stim-verified standard register.
Other (s1,s2) build parametrically from the qubit coords but are NOT
stim-membership-proven -- validate at low noise first (fid~1.0).

Usage:
  python3 rebit_s_worker.py --s1 12 --s2 6 --case S_A --p 0.10 \
      --shots 50 --chunk 3 --out-dir results/rebit_s_1000/chunks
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

# tag -> (kind, input_basis, output_basis)
CASES = {
    "S_A":  ("S", "X", ["Z", "X"]),
    "S_B":  ("S", "Z", ["X", "Z"]),
    "c_XX": ("ctrl", "X", "X"),
    "c_ZZ": ("ctrl", "Z", "Z"),
}


def model_s(s1, s2):
    m = mbqc.MBQC_3D_cluster_state(s1, s2, 2)
    m.layer = 0
    m.qubit_basis = ["V", "F"]
    m.S_rebit(qubits_id=1, ir_qubit_id=0)   # a=q0 (V, I/R), j=q1 (F, comp)
    return m


def model_ctrl(s1, s2, layers=12):
    # volume-matched Id x12 memory on the same register (all-V, the
    # canonical memory reference; matches sweep_rebit_s.py).
    m = mbqc.MBQC_3D_cluster_state(s1, s2, 2)
    for _ in range(layers):
        m.Id(0)
    return m


def run_point(s1, s2, case, sig, shots):
    kind, inb, outb = CASES[case]
    m = model_s(s1, s2) if kind == "S" else model_ctrl(s1, s2)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=s1, s2=s2, N=2, MBQC_model=m,
            noise_variance=sig, noise_type="physical", shots=shots,
            input_logical_basis=inb, output_logical_basis=outb, verbose=False)
    e0 = [r["logical_outcomes"][0]["error"] for r in res]
    e1 = [r["logical_outcomes"][1]["error"] for r in res]
    n = len(res)
    joint = sum(1 for k in range(n) if e0[k] == 0 and e1[k] == 0)
    warn = buf.getvalue().count("could not be closed")
    return dict(successes=joint, shots=n, err_q0=sum(e0), err_q1=sum(e1),
                warnings=warn,
                _out="".join(outb) if isinstance(outb, list) else outb,
                _in=inb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", type=int, required=True)
    ap.add_argument("--s2", type=int, required=True)
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--p", type=float, required=True)      # sig_0
    ap.add_argument("--shots", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--out-dir", default="results/rebit_s_1000/chunks")
    args = ap.parse_args()

    out_dir = os.path.join(REPO_ROOT, args.out_dir) \
        if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ptag = f"{args.p:.4f}".replace(".", "p")
    fname = (f"rs_{args.case}_s{args.s1}x{args.s2}_p{ptag}"
             f"_c{args.chunk:03d}.json")
    fpath = os.path.join(out_dir, fname)
    if os.path.exists(fpath):
        print(f"skip (exists): {fname}", flush=True)
        return

    t0 = time.time()
    r = run_point(args.s1, args.s2, args.case, args.p, args.shots)
    elapsed = time.time() - t0
    rec = dict(case=args.case, kind=CASES[args.case][0],
               s1=args.s1, s2=args.s2, sig_0=args.p, chunk=args.chunk,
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
    print(f"done {fname}: joint {r['successes']}/{r['shots']} in {elapsed:.1f}s "
          f"({elapsed/max(r['shots'],1):.2f}s/shot, warn={r['warnings']})",
          flush=True)


if __name__ == "__main__":
    main()
