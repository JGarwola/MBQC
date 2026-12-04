"""Job list for the noisy benchmark of CNOT_ft (sweeps/cnot_ft_worker.py).

One shell command per line, for an ``xargs -P`` launcher. Four series per
distance: the braid and the volume-matched N=2 memory on the same padded
lattice, each in X->X and Z->Z. Each run pays a fixed setup cost (the
correlation-surface solve, cached per geometry by utils/gf2.py, plus the
graph and noise model), so by default every point is one chunk of all its
shots. Jobs are ordered by distance, then sigma_0, with the braid and its
control side by side. The sigma_0 grid is the v2 campaign's.

Usage:
  python3 sweeps/gen_cnot_ft_jobs.py [--d 6 9 12] [--shots 1000] > results/cnot_ft_jobs.txt
"""
import argparse
import os
import sys

from gen_v2_jobs import SIG_MAIN, chunk_plan

# interpreter written into each job line: $MBQC_PYTHON, else the one running this
PY = os.environ.get("MBQC_PYTHON", sys.executable)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--sig", type=float, nargs="+", default=SIG_MAIN)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--out-dir", default="results/cnot_ft_v2")
    a = ap.parse_args()
    jobs = []
    for d in a.d:
        for sig in a.sig:
            for case in ("cnot", "mem"):
                for basis in ("X", "Z"):
                    for c, n in chunk_plan(a.shots, a.chunk_size):
                        jobs.append(((c, d, sig, basis, case != "cnot"),
                                     f"{PY} sweeps/cnot_ft_worker.py --case {case} --basis {basis} "
                                     f"--d {d} --p {sig} --shots {n} --chunk {c} --out-dir {a.out_dir}"))
    for _, cmd in sorted(jobs):
        print(cmd)


if __name__ == "__main__":
    main()
