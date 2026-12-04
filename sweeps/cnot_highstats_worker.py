"""High-statistics worker for the compact_legacy CNOT marginal/correlation study.

Runs one CHUNK of shots for a given (d, sig_0) and records the full 2x2
contingency table of per-shot logical outcomes:
    n00 = both qubits correct      (error0=0, error1=0)
    n01 = q0 correct, q1 wrong
    n10 = q0 wrong,  q1 correct
    n11 = both wrong

From these, marginals and joint/correlation can be aggregated across chunks:
    fid_q0   = (n00 + n01) / N
    fid_q1   = (n00 + n10) / N
    fid_joint= n00 / N

Independent processes get independent Aer randomness (no seed is set in
run_error_corrected), so chunks are statistically independent samples.

Usage:
    python3 cnot_highstats_worker.py --d 6 --p 0.25 --shots 50 --chunk 3 \
        --out-dir cnot_highstats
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



def run_chunk(d, sig_0, shots):
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    from utils.build_3d_circuit import run_error_corrected

    m = MBQC_3D_cluster_state(s1=d, s2=d, N=2)
    m.Id(0)
    m.CNOT_compact_legacy(0, 1, rail_gap=1)
    m.Id(0)
    n_layers = m.layer

    t0 = time.time()
    res = run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m,
        noise_variance=sig_0, noise_type="physical",
        shots=shots, input_logical_basis="X", output_logical_basis="X",
        verbose=False,
    )
    elapsed = time.time() - t0

    n00 = n01 = n10 = n11 = 0
    for r in res:
        e0 = r["logical_outcomes"][0]["error"] != 0
        e1 = r["logical_outcomes"][1]["error"] != 0
        if not e0 and not e1: n00 += 1
        elif not e0 and e1:   n01 += 1
        elif e0 and not e1:   n10 += 1
        else:                 n11 += 1

    return {
        "d": d, "sig_0": sig_0, "shots": shots, "n_layers": n_layers,
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "elapsed_s": elapsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/cnot_highstats")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(
        args.out_dir,
        f"chunk_d{args.d}_p{args.p:.5f}_c{args.chunk:02d}.json")
    if os.path.exists(path):
        print(f"skip (exists): {path}", flush=True)
        return

    print(f"d={args.d} p={args.p} shots={args.shots} chunk={args.chunk} ...",
          flush=True)
    payload = run_chunk(args.d, args.p, args.shots)
    payload["chunk"] = args.chunk
    payload["noise_model"] = NOISE_MODEL_VERSION
    payload["sampling"] = SAMPLING
    payload["code_hash"] = code_hash()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    print(f"  -> n00={payload['n00']} n01={payload['n01']} "
          f"n10={payload['n10']} n11={payload['n11']} "
          f"({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
