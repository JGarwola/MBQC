"""Chunk worker for the noisy benchmark of the fault-tolerant arch Hadamard.

One chunk of shots for (case, d, sigma_0), GKP noise (v2 model, Stim
sampling). The geometry at each d is diagnostics/ft/h_clearance.H_FT, whose
exact distance equals the memory's (2, 3, 4 at d = 6, 9, 12):
  H_XZ, H_ZX   Id x pre ; H ; Id                       (Hadamard, both axes)
  HH_XX, HH_ZZ Id x pre ; H ; Id x gap ; H ; Id        (H.H = Id)
  M1_XX, M1_ZZ memory with the depth of the single H   (controls)
  M2_XX, M2_ZZ memory with the depth of H.H
The gate models are refused if h_clearance fails them. Idempotent: an
existing chunk file is skipped.

Usage:
    python3 sweeps/hft_worker.py --case H_XZ --d 12 --p 0.08 --shots 1000 \
        --chunk 0 --out-dir results/hft_v2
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

import h_clearance
from utils.checks import code_hash
from utils.cluster_model import MBQC_3D_cluster_state
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.pipeline import run_error_corrected

CASES = ["H_XZ", "H_ZX", "HH_XX", "HH_ZZ", "M1_XX", "M1_ZZ", "M2_XX", "M2_ZZ"]


def build(case, d):
    kind = case.split("_")[0]
    if kind in ("H", "HH"):
        m = h_clearance.ft_model(d, n_gates=1 if kind == "H" else 2)
        fails = h_clearance.check(m)[1]
        if fails:
            sys.exit(f"geometry fails h_clearance, not running: {fails}")
        return m
    L = h_clearance.ft_model(d, n_gates=1 if kind == "M1" else 2).layer
    m = MBQC_3D_cluster_state(d, d, 1)
    for _ in range(L):
        m.Id(0)
    return m


def run_chunk(case, d, sig_0, shots):
    m = build(case, d)
    inb, outb = case[-2], case[-1]
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = run_error_corrected(s1=d, s2=d, N=1, MBQC_model=m, noise_variance=sig_0,
                                  noise_type="physical", shots=shots, input_logical_basis=inb,
                                  output_logical_basis=outb, verbose=False)
    errs = [r["logical_outcomes"][0]["error"] != 0 for r in res]
    return {
        "case": case, "d": d, "sig_0": sig_0, "in": inb, "out": outb,
        "shots": len(errs), "successes": len(errs) - sum(errs), "n_layers": m.layer,
        "geometry": h_clearance.H_FT[d],
        "warnings": buf.getvalue().count("could not be closed"),
        "surface_flags": [list(f) for f in getattr(m, "_surface_flags", [])],
        "elapsed_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=CASES)
    ap.add_argument("--d", type=int, required=True, choices=sorted(h_clearance.H_FT))
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/hft_v2")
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
    print(f"  -> {payload['successes']}/{payload['shots']} warn={payload['warnings']} "
          f"flags={len(payload['surface_flags'])} rss={payload['max_rss_mb']:.0f}MB "
          f"({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
