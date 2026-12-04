"""Aggregate the noisy benchmark of the fault-tolerant dual rebit S.

Sums the chunk files of sweeps/sft_worker.py per (case, d, sigma_0) and
prints, per d, the success rates: run A' (S_A, both qubits) next to the
X->X memory of the same depth (M_XX, both qubits), and run B' (S_B, the I/R
qubit q0 only) next to the X->X memory's two-qubit parity (M_XX_par: run
B' reads q0 as an all-X product of j's and the fresh pair's Xbar, so the
memory's matching readout is Xbar_0 Xbar_1, correct when both or neither
qubit is wrong) and the Z->Z memory (q0 alone and joint). Optionally writes a CSV with one row per series.

Usage:
    python3 sweeps/sft_aggregate.py [--dir results/sft_v2] [--csv results/sft_v2_success.csv]
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

# series name -> (case, scored count key)
SERIES = {"S_A": ("S_A", "ok_joint"), "M_XX": ("M_XX", "ok_joint"),
          "S_B": ("S_B", "ok_q0"), "M_XX_par": ("M_XX", "ok_par"),
          "M_ZZ_q0": ("M_ZZ", "ok_q0"), "M_ZZ": ("M_ZZ", "ok_joint")}


def load(path):
    tot = defaultdict(lambda: defaultdict(int))
    hashes, warn = set(), defaultdict(int)
    for f in glob.glob(os.path.join(path, "*.json")):
        r = json.load(open(f))
        t = tot[(r["case"], r["d"], round(r["sig_0"], 5))]
        for k in ("shots", "ok_joint", "ok_q0"):
            t[k] += r[k]
        # both wrong = err_q0 + err_q1 - (shots - both right)
        t["ok_par"] += r["ok_joint"] + r["err_q0"] + r["err_q1"] - (r["shots"] - r["ok_joint"])
        warn[r["case"]] += r.get("warnings", 0)
        hashes.add(r.get("code_hash"))
    return tot, hashes, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/sft_v2")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    tot, hashes, warn = load(a.dir)
    print(f"{len(tot)} points, code hash {sorted(map(str, hashes))}, "
          f"closure warnings per case {dict(warn)}")
    rows = []
    for d in sorted({k[1] for k in tot}):
        sigs = sorted({k[2] for k in tot if k[1] == d})
        print(f"\nd = {d}: success rate")
        print("sig_0   " + " ".join(f"{s:>8s}" for s in SERIES))
        for s in sigs:
            cells = []
            for name, (case, key) in SERIES.items():
                t = tot.get((case, d, s))
                if not t:
                    cells.append("-")
                    continue
                n, k = t["shots"], t[key]
                p = k / n
                cells.append(f"{p:.3f}")
                rows.append((name, d, s, n, k, p, math.sqrt(p * (1 - p) / n)))
            print(f"{s:.4f}  " + " ".join(f"{c:>8s}" for c in cells))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("series,d,sig_0,shots,successes,success,stderr\n")
            for r in sorted(rows):
                f.write(",".join(map(str, r)) + "\n")
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
