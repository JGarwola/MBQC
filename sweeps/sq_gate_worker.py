"""Single-qubit logical gate fidelity worker (Id / X / Z), GKP/physical noise.

Validated build pattern (from validate_all_gates_xx.py):
    Id:  m.Id(0); m.Id(0); m.Id(0)
    X :  m.Id(0); m.X(0);  m.Id(0)
    Z :  m.Id(0); m.Z(0);  m.Id(0)
N=1, X->X, noise_type='physical'. Success = logical_outcomes[0]['error']==0.

Records the chunk's success count so chunks are additive across runs.

Usage:
  python3 sq_gate_worker.py --gate X --d 9 --p 0.08 --shots 50 --chunk 0 \
      --out-dir sq_results
"""
# --- repo path setup (2026-07 reorganization) ----------------------------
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

import argparse, json, os, sys, time, types
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.checks import code_hash
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **kw: None
sys.modules.setdefault("quimb", fake)


def build(gate, d):
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(s1=d, s2=d, N=1)
    if gate == "Id":
        m.Id(0); m.Id(0); m.Id(0)
    elif gate == "X":
        m.Id(0); m.X(0); m.Id(0)
    elif gate == "Z":
        m.Id(0); m.Z(0); m.Id(0)
    else:
        raise ValueError(gate)
    return m


def run_chunk(gate, d, sig_0, shots):
    from utils.build_3d_circuit import run_error_corrected
    m = build(gate, d)
    n_layers = m.layer
    t0 = time.time()
    res = run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m,
        noise_variance=sig_0, noise_type="physical",
        shots=shots, input_logical_basis="X", output_logical_basis="X",
        verbose=False,
    )
    elapsed = time.time() - t0
    n_ok = sum(1 for r in res if r["logical_outcomes"][0]["error"] == 0)
    return {"gate": gate, "d": d, "sig_0": sig_0, "shots": shots,
            "n_layers": n_layers, "n_ok": n_ok, "elapsed_s": elapsed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, choices=["Id", "X", "Z"])
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/sq_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir,
        f"{args.gate}_d{args.d}_p{args.p:.5f}_c{args.chunk:02d}.json")
    if os.path.exists(path):
        print(f"skip (exists): {path}", flush=True); return
    print(f"{args.gate} d={args.d} p={args.p} shots={args.shots} chunk={args.chunk} ...", flush=True)
    payload = run_chunk(args.gate, args.d, args.p, args.shots)
    payload["chunk"] = args.chunk
    payload["noise_model"] = NOISE_MODEL_VERSION
    payload["sampling"] = SAMPLING
    payload["code_hash"] = code_hash()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    print(f"  -> {args.gate} n_ok={payload['n_ok']}/{args.shots} "
          f"layers={payload['n_layers']} ({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
