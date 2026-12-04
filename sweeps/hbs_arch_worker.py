"""Resumable single-(kind,d,sig,axis,chunk) worker for the BOTH-STRANDS
dislocation Hadamard, ARCH closure (`Hadamard_dislocation_bothstrands(0,
closure="arch")`, the paper's logical H). The arch closure closes the two
converted dual lines into each other by a bulk F-arch and braids the loop
with the reopened x-separated fresh V-pair. Noise is GKP (`physical`).

One invocation runs ONE (kind, d, sig_0, axis, chunk) point of `shots`
shots and atomically writes one JSON keyed by that tuple. Re-running skips
points whose JSON already exists (additive/resumable).

kinds / axes:
  H  + XZ : |+bar> --Hbs(arch)--> read Zbar     (Hadamard X->Z axis)
  H  + ZX : |0bar> --Hbs(arch)--> read Xbar     (Hadamard Z->X axis)
  HH + XX : |+bar> --Hbs;Hbs--> read Xbar       (H·H = Id d-scaling control:
            FIXED weight-4 X̄-star readout at every d, so the d-growing
            Z̄-chain readout floor of the single-H sweep is absent)

Patterns (volume-matched to the memory controls of the `hctrl` family in
sweeps/gen_v2_jobs.py, run by sweeps/memory_chunk_worker.py):
  H  : Id x2 ; Hbs_arch ; Id            (7 layers)  ctrl = Id x7
  HH : Id x2 ; Hbs_arch ; Hbs_arch ; Id (11 layers) ctrl = Id x11

Verification: single arch gate, stim HADAMARD at d∈{6,9} with the
no-bridge control DECOHERED (verification/_dbg_hbothstrands_walkback.py)
and pipeline p=0 det0 on both axes
(verification/_dbg_hbothstrands_pipeline.py). Stacked H·H, stim IDENTITY at
d∈{6,9} with the gate-2-capped control DECOHERED
(verification/_dbg_hbothstrands_stack.py) and pipeline p=0 det0 X->X and
Z->Z plus honesty coins (verification/_dbg_hbothstrands_hh_pipeline.py).
The net byproduct sign is +1, so no fold is applied (utils/pipeline.py
gates the midline Ȳ fold on the variant flag).

Usage:
  python3 hbs_arch_worker.py --d 15 --p 0.10 --kind HH --axis XX \
      --shots 50 --chunk 3 --out-dir results/hbs_arch_v2/chunks
"""
# --- repo path setup -------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "sweeps"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# ---------------------------------------------------------------------------
import sys, types, io, contextlib, time, argparse, json, os
from utils.noise_model import NOISE_MODEL_VERSION, SAMPLING
from utils.checks import code_hash
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc


def model_h(d, closure):
    # Id x2 ; Hbs (spans 4 layers incl. walk-back) ; Id = 7 logical layers
    m = mbqc.MBQC_3D_cluster_state(d, d, 1)
    m.Id(0); m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    m.Id(0)
    return m


def model_hh(d, closure):
    # Id x2 ; Hbs ; Hbs ; Id = 11 logical layers
    m = mbqc.MBQC_3D_cluster_state(d, d, 1)
    m.Id(0); m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    m.Id(0)
    return m


def run_point(kind, d, sig, inb, outb, shots, closure):
    m = model_h(d, closure) if kind == "H" else model_hh(d, closure)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=d, s2=d, N=1, MBQC_model=m,
            noise_variance=sig, noise_type="physical", shots=shots,
            input_logical_basis=inb, output_logical_basis=outb, verbose=False)
    errs = [r["logical_outcomes"][0]["error"] for r in res]
    ok = len(errs) - sum(errs)
    warn = buf.getvalue().count("could not be closed")
    return ok, len(errs), warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)          # sig_0
    ap.add_argument("--kind", choices=["H", "HH"], required=True)
    ap.add_argument("--axis", required=True,
                    help="XZ/ZX for H; XX for HH")
    ap.add_argument("--shots", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--closure", default="arch", choices=["arch", "core"])
    ap.add_argument("--out-dir", default="results/hbs_arch_1000/chunks")
    args = ap.parse_args()

    inb, outb = args.axis[0], args.axis[1]
    out_dir = os.path.join(REPO_ROOT, args.out_dir) \
        if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ptag = f"{args.p:.4f}".replace(".", "p")
    fname = (f"hbs_{args.kind}_d{args.d}_{args.axis}_p{ptag}"
             f"_c{args.chunk:03d}.json")
    fpath = os.path.join(out_dir, fname)
    if os.path.exists(fpath):
        print(f"skip (exists): {fname}", flush=True)
        return

    t0 = time.time()
    ok, n, warn = run_point(args.kind, args.d, args.p, inb, outb,
                            args.shots, args.closure)
    elapsed = time.time() - t0
    rec = dict(kind=args.kind, d=args.d, sig_0=args.p, axis=args.axis,
               **{"in": inb, "out": outb},
               chunk=args.chunk, successes=ok, shots=n,
               warnings=warn, elapsed_s=round(elapsed, 2),
               closure=args.closure, noise_type="physical",
               noise_model=NOISE_MODEL_VERSION, sampling=SAMPLING,
               code_hash=code_hash())
    tmp = fpath + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, fpath)
    print(f"done {fname}: {ok}/{n} in {elapsed:.1f}s "
          f"({elapsed/max(n,1):.2f}s/shot, warn={warn})", flush=True)


if __name__ == "__main__":
    main()
