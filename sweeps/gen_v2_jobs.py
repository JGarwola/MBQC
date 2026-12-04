"""Job list for re-running every GKP-noise benchmark of the paper under the
corrected (v2) noise model of utils/noise_model.py.

One shell command per line, for ``sweeps/run_v2_local.sh`` (xargs -P on
one machine) or a SLURM node launcher.  Every worker is idempotent (skips
chunk files already on disk), so re-running a launcher resumes an
interrupted campaign.  Both profiles use the same chunk size per distance,
so the full profile only adds chunks on top of the local one.

Jobs are ordered by chunk index first: every point gets its first chunk
before any point gets its second, so a partially finished campaign already
covers the whole grid.

All output goes to results/*_v2/ so v2 chunks never mix with the published
(v1) data; every chunk JSON also records ``"noise_model": "v2"``.

Families (paper figure / table in brackets):
  memar   noiseless-boundary memory, fixed aspect ratio: L = 2d/3 + 1, so the
          noisy depth between the noiseless half-layers (margin 0.5) is 2d/3
          [Fig. mem_nb_ar_threshold, Eq. mem_threshold_bulk]
  mem     memory Id x10, X->X                         [Fig. mem_1000, Table I]
  cnot    CNOT_compact_legacy, joint X->X              [Fig. cnot_1000, Table I]
  hbs     arch dislocation H (X->Z, Z->X) and H.H (X->X) [Figs. hbs_arch_*]
  hctrl   volume-matched controls: Id x7 Z->Z / X->X, Id x11 X->X
  srebit  dual rebit S, arch closure, runs A' and B'   [Fig. rebit_s_dual]
  sctrl   rebit-S controls Id x12 on (12, 6), X->X and Z->Z
  sq      X-bar / Z-bar, L = 3                          [Table I]
  layers  depth sweep at d = 12                         [Fig. mem_layers]

Profiles:
  full    the paper's statistics: d in {6, 9, 12, 15}, 10^3 shots per
          point (2x10^3 for memar, 200 for sq)
  local   a quick subset: d in {6, 9, 12}, fewer shots

Usage:
  python3 sweeps/gen_v2_jobs.py --warm  > results/v2_warm.txt
  python3 sweeps/gen_v2_jobs.py         > results/v2_jobs.txt
  python3 sweeps/gen_v2_jobs.py --cost             # CPU-hour estimate
"""
import argparse

PY = "python3"

# sigma_0 grids.  The v2 accumulated noise on the bulk X measurements is
# ~1.36x the v1 noise (Appendix A), so the v1 grids are scaled down.
# The knees lie at 0.085-0.095, so half-steps are added there; above 0.10
# every curve is saturated.
SIG_MAIN = sorted([round(0.040 + 0.005 * k, 4) for k in range(13)]  # 0.040..0.100
                  + [0.0825, 0.0875, 0.0925, 0.0975])
SIG_AR = [round(0.050 + 0.0025 * k, 5) for k in range(21)]           # 0.050..0.100
SIG_TABLE = [0.06, 0.075]                                            # Table I
LAYERS_L = [4, 6, 8, 10, 12, 14, 16, 18, 20]

CHUNK = {6: 500, 9: 250, 12: 200, 15: 100}      # shots per chunk file
# Stim-path cost of an Id x10 memory chunk on the 8-core workstation (cached
# reference): FIXED seconds per chunk + PER_SHOT seconds, both ~ depth
FIXED = {6: 3.0, 9: 12.0, 12: 38.0, 15: 100.0}
PER_SHOT = {6: 0.05, 9: 0.15, 12: 0.36, 15: 0.75}
WARM = {6: 5.0, 9: 70.0, 12: 440.0, 15: 1900.0}  # reference sample, Id x10

PROFILES = {
    "full": dict(
        D=[6, 9, 12, 15],
        shots={"memar": 2000, "mem": 1000, "cnot": 1000, "hbs": 1000, "hctrl": 1000,
               "srebit": 1000, "sctrl": 1000, "sq": 200, "layers": 1000},
        sig_ar=SIG_AR, layers_d=12,
    ),
    "local": dict(
        D=[6, 9, 12],
        shots={"memar": 1000, "mem": 500, "cnot": 500, "hbs": 500, "hctrl": 500,
               "srebit": 500, "sctrl": 500, "sq": 200, "layers": 400},
        sig_ar=SIG_AR[::2], layers_d=12,
    ),
}


def chunk_plan(total, step):
    out, done, k = [], 0, 0
    while done < total:
        n = min(step, total - done)
        out.append((k, n)); done += n; k += 1
    return out


def cost(d, n, depth):
    return (FIXED[d] + PER_SHOT[d] * n) * depth / 10


def mem_cmd(d, L, sig, n, c, out, basis="X", nb=False):
    return (f"{PY} sweeps/memory_chunk_worker.py --d {d} --layers {L} --p {sig} "
            f"--shots {n} --chunk {c} --out-dir {out} --basis {basis}"
            + (" --noiseless-boundary" if nb else ""))


def build(profile, families):
    """Returns (jobs, warm): jobs = [(chunk, prio, cost, fam, cmd)],
    warm = {geometry command: cost}."""
    P = PROFILES[profile]
    D, S = P["D"], P["shots"]
    jobs, warm = [], {}

    def add(prio, fam, d, depth, total, step, make, warm_args):
        warm[f"{PY} sweeps/warm_stim_cache.py {warm_args}"] = WARM[d] * depth / 10
        for c, n in chunk_plan(total, step):
            jobs.append((c, prio, cost(d, n, depth), fam, make(c, n)))

    for d in D:
        if "memar" in families:
            L = 2 * d // 3 + 1          # noisy depth L - 1 = 2d/3
            for sig in P["sig_ar"]:
                add(0, "memar", d, L, S["memar"], CHUNK[d],
                    lambda c, n: mem_cmd(d, L, sig, n, c, "results/mem_nb_v2", nb=True),
                    f"mem {d} {L} X")
        if "mem" in families:
            for sig in SIG_MAIN:
                add(1, "mem", d, 10, S["mem"], CHUNK[d],
                    lambda c, n: mem_cmd(d, 10, sig, n, c, "results/mem_1000_v2"),
                    f"mem {d} 10 X")
        if "cnot" in families:
            for sig in SIG_MAIN:
                add(2, "cnot", d, 20, S["cnot"], CHUNK[d],
                    lambda c, n: (f"{PY} sweeps/cnot_highstats_worker.py --d {d} --p {sig} "
                                  f"--shots {n} --chunk {c} --out-dir results/cnot_1000_v2"),
                    f"cnot {d}")
        if "hbs" in families:
            for sig in SIG_MAIN:
                for kind, axis, L in (("H", "XZ", 7), ("H", "ZX", 7), ("HH", "XX", 11)):
                    add(3, "hbs", d, L * 1.3, S["hbs"], CHUNK[d],
                        lambda c, n: (f"{PY} sweeps/hbs_arch_worker.py --d {d} --p {sig} "
                                      f"--kind {kind} --axis {axis} --shots {n} --chunk {c} "
                                      f"--out-dir results/hbs_arch_v2/chunks"),
                        f"hbs {d} {kind} {axis}")
        if "hctrl" in families:
            for sig in SIG_MAIN:
                for L, basis in ((7, "Z"), (7, "X"), (11, "X")):
                    add(3, "hctrl", d, L, S["hctrl"], CHUNK[d],
                        lambda c, n: mem_cmd(d, L, sig, n, c, "results/hbs_ctrl_v2", basis),
                        f"mem {d} {L} {basis}")
        if "sq" in families:
            for sig in SIG_TABLE:
                for gate in ("X", "Z"):
                    add(5, "sq", d, 3, S["sq"], CHUNK[d],
                        lambda c, n: (f"{PY} sweeps/sq_gate_worker.py --gate {gate} --d {d} "
                                      f"--p {sig} --shots {n} --chunk {c} --out-dir results/sq_v2"),
                        f"sq {gate} {d}")
    # the rebit S is locked to its (s1, s2) = (12, 6) template: cost ~ d=9
    if "srebit" in families:
        for sig in SIG_MAIN:
            for case in ("dA_arch", "dB_arch"):
                add(4, "srebit", 9, 25, S["srebit"], 250,
                    lambda c, n: (f"{PY} sweeps/rebit_s_dual_worker.py --case {case} --p {sig} "
                                  f"--shots {n} --chunk {c} --out-dir results/rebit_s_dual_v2/chunks"),
                    f"srebit {case}")
    if "sctrl" in families:
        for sig in SIG_MAIN:
            for case in ("c_XX", "c_ZZ"):
                add(4, "sctrl", 9, 25, S["sctrl"], 250,
                    lambda c, n: (f"{PY} sweeps/rebit_s_worker.py --s1 12 --s2 6 --case {case} "
                                  f"--p {sig} --shots {n} --chunk {c} "
                                  f"--out-dir results/rebit_s_v2/chunks"),
                    f"sctrl {case}")
    if "layers" in families:
        d = P["layers_d"]
        for L in LAYERS_L:
            for sig in SIG_MAIN:
                add(6, "layers", d, L, S["layers"], CHUNK[d],
                    lambda c, n: mem_cmd(d, L, sig, n, c, "results/mem_layers_v2"),
                    f"mem {d} {L} X")
    jobs.sort(key=lambda j: (j[0], j[1], -j[2]))
    return jobs, warm


def main():
    fams_all = ["memar", "mem", "cnot", "hbs", "hctrl", "srebit", "sctrl", "sq", "layers"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="full")
    ap.add_argument("--families", nargs="+", default=fams_all, choices=fams_all)
    ap.add_argument("--warm", action="store_true",
                    help="emit the reference-sample warm-up jobs instead")
    ap.add_argument("--cost", action="store_true", help="print a CPU-hour estimate")
    args = ap.parse_args()
    jobs, warm = build(args.profile, args.families)
    if args.cost:
        tot = {}
        for _, _, c, f, _ in jobs:
            tot[f] = tot.get(f, 0) + c
        for f in args.families:
            print(f"{f:8s} {tot.get(f, 0) / 3600:8.1f} CPU-h")
        print(f"{'warm-up':8s} {sum(warm.values()) / 3600:8.1f} CPU-h, {len(warm)} geometries")
        print(f"{'total':8s} {(sum(tot.values()) + sum(warm.values())) / 3600:8.1f} CPU-h, "
              f"{len(jobs)} jobs")
        return
    if args.warm:
        for cmd, _ in sorted(warm.items(), key=lambda kv: -kv[1]):
            print(cmd)
        return
    for *_, cmd in jobs:
        print(cmd)


if __name__ == "__main__":
    main()
