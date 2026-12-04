"""Resumable (chunk-checkpointed) quantum-memory worker.

Runs ONE chunk of `shots` Id-memory shots for (d, layers, sig_0) and saves
the chunk's success count immediately, so an interrupted sweep loses at most
one chunk's worth of shots. Chunks are additive: the aggregator sums n_ok and
shots across all chunks for a given (d, layers, sig_0).

Gate sequence: MBQC_3D_cluster_state(d, d, N=1); Id() x `layers`; measure X->X
under physical/GKP noise. Success = logical_outcomes[0]['error'] == 0.

Chunk file: <out-dir>/memory_d<d>_L<layers>_p<sig>_c<chunk:03d>.json
  {d, n_layers, sig_0, shots, n_ok, elapsed_s, chunk}

Idempotent: skips a chunk whose JSON already exists (unless --force).

Usage:
  python3 memory_chunk_worker.py --d 12 --layers 10 --p 0.10 \
      --shots 25 --chunk 3 --out-dir memory_demo_L10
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


def run_chunk(d, layers, sig_0, shots, noiseless_boundary=False,
              nb_margin=0.5, basis="X"):
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    from utils.build_3d_circuit import run_error_corrected
    m = MBQC_3D_cluster_state(s1=d, s2=d, N=1)
    for _ in range(layers):
        m.Id(0)
    t0 = time.time()
    res = run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m,
        noise_variance=sig_0, noise_type="physical", shots=shots,
        input_logical_basis=basis, output_logical_basis=basis, verbose=False,
        noiseless_input=noiseless_boundary,
        noiseless_output=noiseless_boundary,
        noiseless_boundary_margin=nb_margin if noiseless_boundary else 0.0)
    elapsed = time.time() - t0
    n_ok = sum(1 for r in res if r["logical_outcomes"][0]["error"] == 0)
    return {"d": d, "n_layers": layers, "sig_0": sig_0, "shots": shots,
            "n_ok": n_ok, "elapsed_s": elapsed, "basis": basis,
            "noiseless_boundary": noiseless_boundary,
            "nb_margin": nb_margin if noiseless_boundary else 0.0}


def chunk_path(out_dir, d, layers, sig_0, chunk, noiseless_boundary=False,
               basis="X"):
    # basis "X" keeps the historical names ("memory_d..."/"memory_nb_d...");
    # Z-basis chunks get their own tag so aggregators never mix sectors.
    tag = ("nb" if noiseless_boundary else "") + ("" if basis == "X" else basis)
    tag = tag + "_" if tag else ""
    return os.path.join(
        out_dir, f"memory_{tag}d{d}_L{layers}_p{sig_0:.5f}_c{chunk:03d}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default="results/memory_demo_L10")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--noiseless-boundary", action="store_true",
                    help="zero measurement noise on the z=0 input plane and "
                         "the logical readout sites (bulk-threshold mode)")
    ap.add_argument("--nb-margin", type=float, default=0.5,
                    help="z-depth of the noiseless boundary slab (default "
                         "0.5 = include the adjacent fractional planes, "
                         "whose truncated syndrome cubes carry part of the "
                         "readout floor)")
    ap.add_argument("--basis", choices=["X", "Z"], default="X",
                    help="memory basis: X->X measures the logical-Z error "
                         "channel (|Zbar|=d/3 chains); Z->Z measures the "
                         "logical-X channel (the fixed weight-4 loop)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = chunk_path(args.out_dir, args.d, args.layers, args.p, args.chunk,
                      args.noiseless_boundary, args.basis)
    if os.path.exists(path) and not args.force:
        print(f"skip (exists): {path}", flush=True); return
    print(f"d={args.d} L={args.layers} p={args.p} shots={args.shots} "
          f"chunk={args.chunk} nb={args.noiseless_boundary} "
          f"basis={args.basis} ...", flush=True)
    payload = run_chunk(args.d, args.layers, args.p, args.shots,
                        args.noiseless_boundary, args.nb_margin, args.basis)
    payload["chunk"] = args.chunk
    payload["noise_model"] = NOISE_MODEL_VERSION
    payload["sampling"] = SAMPLING
    payload["code_hash"] = code_hash()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)   # atomic: a half-written chunk never appears done
    import resource
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"  -> n_ok={payload['n_ok']}/{args.shots} "
          f"({payload['elapsed_s']:.0f}s)  PEAK_RSS_KB {rss_kb} "
          f"saved {os.path.basename(path)}",
          flush=True)


if __name__ == "__main__":
    main()
