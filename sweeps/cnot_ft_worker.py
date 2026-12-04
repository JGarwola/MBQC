"""Chunk worker for the noisy benchmark of the rescaled braid CNOT_ft.

One chunk of shots for (case, basis, d, sigma_0), GKP noise (v2 model, Stim
sampling). Case "cnot" is ``Id x3; CNOT_ft(0, 1); Id x4`` on the padded
width-5 lattice of ``diagnostics/ft/cnot_ft.py`` (FT_LATTICE, FT_BRAID);
case "mem" is the N=2 memory on the same lattice with the same depth. Both
qubits are prepared and read in ``basis``. The chunk records the 2x2 table
of per-shot logical errors:
    n00 both correct, n01 q1 wrong, n10 q0 wrong, n11 both wrong,
so the joint success is n00 / N.

The braid is refused if diagnostics/ft/clearance.py fails it. Idempotent:
an existing chunk file is skipped.

Usage:
    python3 sweeps/cnot_ft_worker.py --case cnot --basis Z --d 9 --p 0.08 \
        --shots 250 --chunk 0 --out-dir results/cnot_ft_v2
"""
# --- repo path setup (2026-07 reorganization) ----------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "diagnostics", "ft"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import argparse, json, os, resource, sys, time, types

fake = types.ModuleType("quimb"); fake.measure = lambda *a, **kw: None
sys.modules.setdefault("quimb", fake)

import cnot_ft
from clearance import check
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.checks import code_hash
from utils.pipeline import run_error_corrected


def run_chunk(case, basis, d, sig_0, shots):
    m = cnot_ft.ft_model(d, case)
    if case == "cnot":
        fails = check(m, min(2 * d // 3 - d // 3, 4))[2]
        if fails:
            sys.exit(f"geometry fails the clearance check, not running: {fails}")
    t0 = time.time()
    res = run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m,
        noise_variance=sig_0, noise_type="physical",
        shots=shots, input_logical_basis=basis, output_logical_basis=basis,
        verbose=False,
    )
    elapsed = time.time() - t0
    n = [[0, 0], [0, 0]]
    for r in res:
        n[r["logical_outcomes"][0]["error"] != 0][r["logical_outcomes"][1]["error"] != 0] += 1
    return {
        "case": case, "basis": basis, "d": d, "sig_0": sig_0, "shots": shots,
        "s1": m.s1, "s2": m.s2, "n_layers": m.layer,
        "pad": list(cnot_ft.PAD), "top": cnot_ft.TOP, "braid": cnot_ft.FT_BRAID,
        "n00": n[0][0], "n01": n[0][1], "n10": n[1][0], "n11": n[1][1],
        "surface_flags": [list(f) for f in getattr(m, "_surface_flags", [])],
        "elapsed_s": elapsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=["cnot", "mem"])
    ap.add_argument("--basis", required=True, choices=["X", "Z"])
    ap.add_argument("--d", type=int, required=True, choices=sorted(cnot_ft.FT_LATTICE))
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/cnot_ft_v2")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(
        args.out_dir,
        f"{args.case}_{args.basis}{args.basis}_d{args.d}_p{args.p:.5f}_c{args.chunk:02d}.json")
    if os.path.exists(path):
        print(f"skip (exists): {path}", flush=True)
        return

    print(f"{args.case} {args.basis}->{args.basis} d={args.d} p={args.p} "
          f"shots={args.shots} chunk={args.chunk} ...", flush=True)
    payload = run_chunk(args.case, args.basis, args.d, args.p, args.shots)
    payload["chunk"] = args.chunk
    payload["noise_model"] = NOISE_MODEL_VERSION
    payload["sampling"] = SAMPLING
    payload["code_hash"] = code_hash()
    payload["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    print(f"  -> n00={payload['n00']} n01={payload['n01']} n10={payload['n10']} "
          f"n11={payload['n11']} flags={len(payload['surface_flags'])} "
          f"rss={payload['max_rss_mb']:.0f}MB "
          f"({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
