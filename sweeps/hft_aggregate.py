"""Aggregate the noisy benchmark of the fault-tolerant arch Hadamard.

Sums the chunk files of sweeps/hft_worker.py per (case, d, sigma_0) and
prints, per d, the success rate of every case: the Hadamard (H_XZ, H_ZX)
next to the memory of the same depth (M1_XX, M1_ZZ), and H.H (HH_XX,
HH_ZZ) next to its memory (M2_XX, M2_ZZ). Optionally writes a CSV.

Usage:
    python3 sweeps/hft_aggregate.py [--dir results/hft_v2] [--csv results/hft_v2_success.csv]
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

CASES = ["H_XZ", "H_ZX", "M1_XX", "M1_ZZ", "HH_XX", "HH_ZZ", "M2_XX", "M2_ZZ"]


def load(path):
    tot = defaultdict(lambda: [0, 0, 0, set()])
    for f in glob.glob(os.path.join(path, "*.json")):
        r = json.load(open(f))
        t = tot[(r["case"], r["d"], round(r["sig_0"], 5))]
        t[0] += r["shots"]
        t[1] += r["successes"]
        t[2] += r.get("warnings", 0)
        t[3].add(r.get("code_hash"))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/hft_v2")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    tot = load(a.dir)
    hashes = set().union(*(t[3] for t in tot.values()))
    print(f"{len(tot)} points, code hash {sorted(map(str, hashes))}, "
          f"closure warnings {sum(t[2] for t in tot.values())}")
    rows = []
    for d in sorted({k[1] for k in tot}):
        sigs = sorted({k[2] for k in tot if k[1] == d})
        print(f"\nd = {d}: success rate")
        print("sig_0   " + " ".join(f"{c:>6s}" for c in CASES))
        for s in sigs:
            cells = []
            for case in CASES:
                n, k = tot.get((case, d, s), [0, 0])[:2]
                cells.append(f"{k / n:.3f}" if n else "  -  ")
                if n:
                    p = k / n
                    rows.append((case, d, s, n, k, p, math.sqrt(p * (1 - p) / n)))
            print(f"{s:.4f}  " + " ".join(f"{c:>6s}" for c in cells))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("case,d,sig_0,shots,successes,success,stderr\n")
            for r in sorted(set(rows)):
                f.write(",".join(map(str, r)) + "\n")
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
