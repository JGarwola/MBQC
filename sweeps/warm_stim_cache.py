"""Pre-compute the Stim reference sample of one benchmark geometry.

The pipeline's Stim sampler caches the noiseless reference sample of every
circuit (utils/pipeline.py, ``_sample_with_classical_flips``).  At d >= 12
computing it takes minutes, so a campaign first runs one warm-up per
geometry (sweeps/gen_v2_jobs.py --warm) and only then the chunk jobs, which
all hit the cache.  The reference does not depend on sigma_0.

Usage (arguments mirror the chunk workers):
  warm_stim_cache.py mem    D LAYERS BASIS
  warm_stim_cache.py cnot   D
  warm_stim_cache.py hbs    D KIND AXIS
  warm_stim_cache.py srebit CASE
  warm_stim_cache.py sctrl  CASE
  warm_stim_cache.py sq     GATE D
"""
# --- repo path setup -----------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "sweeps"), REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------
import sys
import time

SIG = 1e-3            # any sigma_0 > 0 selects the Stim path; one shot


def main():
    fam, args = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    if fam == "mem":
        from memory_chunk_worker import run_chunk
        run_chunk(int(args[0]), int(args[1]), SIG, 1, basis=args[2])
    elif fam == "cnot":
        from cnot_highstats_worker import run_chunk
        run_chunk(int(args[0]), SIG, 1)
    elif fam == "hbs":
        from hbs_arch_worker import run_point
        run_point(args[1], int(args[0]), SIG, args[2][0], args[2][1], 1, "arch")
    elif fam == "srebit":
        from rebit_s_dual_worker import run_point
        run_point(args[0], SIG, 1)
    elif fam == "sctrl":
        from rebit_s_worker import run_point
        run_point(12, 6, args[0], SIG, 1)
    elif fam == "sq":
        from sq_gate_worker import run_chunk
        run_chunk(args[0], int(args[1]), SIG, 1)
    else:
        raise SystemExit(f"unknown family {fam!r}")
    print(f"warm {fam} {' '.join(args)}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
