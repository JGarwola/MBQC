"""Aggregate the v2 (corrected noise model) chunk JSONs into CSV tables.

Reads results/*_v2/ (written by the jobs of sweeps/gen_v2_jobs.py) and
writes, in the formats of the published v1 tables:

  results/mem_nb_ar_v2_success.csv    d, n_layers, sig_0, n_ok, shots, success
  results/mem_1000_v2_success.csv     d, sig_0, success, se, shots
  results/cnot_1000_v2_success.csv    d, sig_0, joint_fid, se, shots
  results/hbs_arch_v2_sweep.csv       kind, d, axis, sig_0, successes, shots,
                                      fidelity, logical_error_rate, stderr
                                      (kinds H, HH, ctrl7, ctrl11)
  results/rebit_s_dual_v2_sweep.csv   case, sig_0, successes, shots, fidelity,
                                      stderr, fid_q0, fid_q1, warnings
  results/rebit_s_v2_sweep.csv        same columns as rebit_s_1000_sweep.csv
                                      (control cases c_XX, c_ZZ)
  results/sq_v2_sweep.csv             gate, d, sig_0, n_ok, shots, success, stderr
  results/mem_layers_v2/mem_layers_v2.csv   d, n_layers, sig_0, shots, n_ok, success

Chunks without ``"noise_model": "v2"``, ``"sampling": "correlated"`` and a
``"code_hash"`` are refused, and all chunks must share one code hash (the
decoder source, utils/checks.py), so v1 data, pre-fix v2 data and data from
two decoder versions can never mix in a v2 table.

Usage:  python3 sweeps/v2_aggregate.py
"""
import collections
import csv
import glob
import json
import math
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO_ROOT, "results")


HASHES = set()        # decoder source hash of every chunk read


def chunks(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(f) as fh:
            j = json.load(fh)
        if j.get("noise_model") != "v2":
            raise SystemExit(f"{f}: not a v2 chunk (noise_model={j.get('noise_model')!r})")
        if j.get("sampling") != "correlated":
            raise SystemExit(f"{f}: sampled without correlations (sampling={j.get('sampling')!r})")
        if not j.get("code_hash"):
            raise SystemExit(f"{f}: no code_hash (decoded before the full-boundary checks)")
        HASHES.add(j["code_hash"])
        if len(HASHES) > 1:
            raise SystemExit(f"{f}: chunks from different decoder versions {sorted(HASHES)}")
        out.append(j)
    return out


def se(p, n):
    return math.sqrt(max(p * (1 - p), 0.0) / n) if n else 0.0


def write(path, header, rows):
    with open(os.path.join(RES, path), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote results/{path} ({len(rows)} rows)")


def memory_table(pattern, key):
    acc = collections.defaultdict(lambda: [0, 0])
    for j in chunks(pattern):
        k = key(j)
        acc[k][0] += j["n_ok"]
        acc[k][1] += j["shots"]
    return acc


def main():
    # fixed-aspect-ratio noiseless-boundary memory
    acc = memory_table("mem_nb_v2/*.json", lambda j: (j["d"], j["n_layers"], j["sig_0"]))
    write("mem_nb_ar_v2_success.csv", ["d", "n_layers", "sig_0", "n_ok", "shots", "success"],
          [(d, L, s, ok, n, f"{ok / n:.6f}") for (d, L, s), (ok, n) in sorted(acc.items())])

    # memory L = 10
    acc = memory_table("mem_1000_v2/*.json", lambda j: (j["d"], j["sig_0"]))
    write("mem_1000_v2_success.csv", ["d", "sig_0", "success", "se", "shots"],
          [(d, s, round(ok / n, 6), round(se(ok / n, n), 6), n)
           for (d, s), (ok, n) in sorted(acc.items())])

    # CNOT, joint success = n00
    acc = collections.defaultdict(lambda: [0, 0])
    for j in chunks("cnot_1000_v2/*.json"):
        acc[(j["d"], j["sig_0"])][0] += j["n00"]
        acc[(j["d"], j["sig_0"])][1] += j["shots"]
    write("cnot_1000_v2_success.csv", ["d", "sig_0", "joint_fid", "se", "shots"],
          [(d, s, round(ok / n, 6), round(se(ok / n, n), 6), n)
           for (d, s), (ok, n) in sorted(acc.items())])

    # arch Hadamard + volume-matched controls
    acc = collections.defaultdict(lambda: [0, 0])
    for j in chunks("hbs_arch_v2/chunks/*.json"):
        k = (j["kind"], j["d"], j["axis"], j["sig_0"])
        acc[k][0] += j["successes"]
        acc[k][1] += j["shots"]
    for j in chunks("hbs_ctrl_v2/*.json"):
        kind = {7: "ctrl7", 11: "ctrl11"}[j["n_layers"]]
        k = (kind, j["d"], j["basis"] * 2, j["sig_0"])
        acc[k][0] += j["n_ok"]
        acc[k][1] += j["shots"]
    rows = []
    for (kind, d, axis, s), (ok, n) in sorted(acc.items()):
        f = ok / n
        rows.append((kind, d, axis, s, ok, n, f"{f:.4f}", f"{1 - f:.4f}", f"{se(f, n):.4f}"))
    write("hbs_arch_v2_sweep.csv", ["kind", "d", "axis", "sig_0", "successes", "shots",
                                    "fidelity", "logical_error_rate", "stderr"], rows)

    # dual rebit S (arch) and its Id x12 controls
    def rebit_rows(pattern):
        acc = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
        for j in chunks(pattern):
            a = acc[(j["case"], j["sig_0"])]
            a[0] += j["successes"]; a[1] += j["shots"]
            a[2] += j["err_q0"]; a[3] += j["err_q1"]; a[4] += j["warnings"]
        return acc
    acc = rebit_rows("rebit_s_dual_v2/chunks/*.json")
    write("rebit_s_dual_v2_sweep.csv",
          ["case", "sig_0", "successes", "shots", "fidelity", "stderr", "fid_q0",
           "fid_q1", "warnings"],
          [(c, s, ok, n, f"{ok / n:.4f}", f"{se(ok / n, n):.4f}", f"{1 - e0 / n:.4f}",
            f"{1 - e1 / n:.4f}", w) for (c, s), (ok, n, e0, e1, w) in sorted(acc.items())])
    acc = rebit_rows("rebit_s_v2/chunks/*.json")
    write("rebit_s_v2_sweep.csv",
          ["s1", "s2", "case", "sig_0", "successes", "shots", "fidelity",
           "logical_error_rate", "stderr", "fid_q0", "fid_q1"],
          [(12, 6, c, s, ok, n, f"{ok / n:.4f}", f"{1 - ok / n:.4f}", f"{se(ok / n, n):.4f}",
            f"{1 - e0 / n:.4f}", f"{1 - e1 / n:.4f}")
           for (c, s), (ok, n, e0, e1, w) in sorted(acc.items())])

    # X-bar / Z-bar at L = 3
    acc = memory_table("sq_v2/*.json", lambda j: (j["gate"], j["d"], j["sig_0"]))
    write("sq_v2_sweep.csv", ["gate", "d", "sig_0", "n_ok", "shots", "success", "stderr"],
          [(g, d, s, ok, n, f"{ok / n:.4f}", f"{se(ok / n, n):.4f}")
           for (g, d, s), (ok, n) in sorted(acc.items())])

    # depth sweep
    acc = memory_table("mem_layers_v2/*.json", lambda j: (j["d"], j["n_layers"], j["sig_0"]))
    write(os.path.join("mem_layers_v2", "mem_layers_v2.csv"),
          ["d", "n_layers", "sig_0", "shots", "n_ok", "success"],
          [(d, L, s, n, ok, f"{ok / n:.6f}") for (d, L, s), (ok, n) in sorted(acc.items())])


if __name__ == "__main__":
    main()
