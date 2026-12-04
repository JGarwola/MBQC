"""Job list for the noisy benchmark of the fault-tolerant dual rebit S
(sweeps/sft_worker.py). Four series per distance: the gate's runs A' and B'
and the depth-matched N = 2 memory on the same padded lattice, X->X and
Z->Z. Every point is one chunk of all its shots (the setup is a fixed cost
per run). Jobs are ordered by distance, then sigma_0. The sigma_0 grid is
the v2 campaign's.

Usage:
  python3 sweeps/gen_sft_jobs.py [--d 6 9 12] [--shots 1000] > results/sft_jobs.txt
"""
import argparse
import os
import sys

from gen_v2_jobs import SIG_MAIN, chunk_plan
CASES = ["S_A", "S_B", "M_XX", "M_ZZ"]   # as sft_worker.CASES

# interpreter written into each job line: $MBQC_PYTHON, else the one running this
PY = os.environ.get("MBQC_PYTHON", sys.executable)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--sig", type=float, nargs="+", default=SIG_MAIN)
    ap.add_argument("--out-dir", default="results/sft_v2")
    a = ap.parse_args()
    for d in a.d:
        for sig in a.sig:
            for case in CASES:
                for c, n in chunk_plan(a.shots, a.chunk_size):
                    print(f"{PY} sweeps/sft_worker.py --case {case} --d {d} --p {sig} "
                          f"--shots {n} --chunk {c} --out-dir {a.out_dir}")


if __name__ == "__main__":
    main()
