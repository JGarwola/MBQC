"""Sanity checks on partial or complete v2 (corrected noise model) data.

  python3 sweeps/v2_sanity.py

For every family with chunks on disk (results/*_v2/) it checks:
  1. every chunk is tagged "noise_model": "v2";
  2. the logical error grows with sigma_0 (flags any drop > 3 standard errors);
  3. the deep sub-threshold points are nearly error-free;
  4. below the crossing the error falls with d (flags inversions > 3 SE);
  5. the bulk-variance rescaling against the published v1 data: the bulk X
     measurements have unit-noise variance 67/3 in v2 and 12.06 in v1, so a
     v2 point at sigma_0 should resemble the v1 point at k*sigma_0 with
     k = sqrt(22.33/12.06) = 1.361 (exact only if the bulk X measurements
     dominate; boundary and Z measurements break it at the 10-20% level).
"""
import collections
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
K = math.sqrt((67 / 3) / 12.06)


def load(pattern, key, ok_field):
    tab = collections.defaultdict(lambda: [0, 0])
    tags = collections.Counter()
    for f in glob.glob(os.path.join(RES, pattern)):
        j = json.load(open(f))
        tags[j.get("noise_model")] += 1
        k = key(j)
        if k is None:
            continue
        tab[k][0] += j[ok_field]
        tab[k][1] += j["shots"]
    return tab, tags


def err(ok, n):
    e = 1 - ok / n
    return e, math.sqrt(max(e * (1 - e), 1 / n) / n)


def v1_curve(path, col):
    """d -> sorted [(sig, err)] from a published v1 CSV."""
    import csv
    out = collections.defaultdict(list)
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        out[int(r["d"])].append((float(r["sig_0"]), 1 - float(r[col])))
    for v in out.values():
        v.sort()
    return out


def interp(curve, s):
    for (s0, e0), (s1, e1) in zip(curve, curve[1:]):
        if s0 <= s <= s1:
            return e0 + (e1 - e0) * (s - s0) / (s1 - s0)
    return None


def check(name, tab, tags, v1=None, deep=0.05):
    if not tab:
        return
    print(f"\n=== {name}: {sum(n for _, n in tab.values())} shots, "
          f"{len(tab)} (group, sigma) points, tags {dict(tags)}")
    if set(tags) != {"v2"}:
        print("  !! chunks without the v2 tag")
    groups = collections.defaultdict(dict)
    for (g, s), (ok, n) in tab.items():
        groups[g][s] = err(ok, n) + (n,)
    for g in sorted(groups):
        pts = sorted(groups[g].items())
        line = "  ".join(f"{s:.4g}:{e:.3f}" for s, (e, se, n) in pts)
        print(f"  {g}: {line}")
        for (s0, (e0, se0, _)), (s1, (e1, se1, _)) in zip(pts, pts[1:]):
            if e1 < e0 - 3 * math.hypot(se0, se1):
                print(f"  !! {g}: error drops {e0:.3f} -> {e1:.3f} from {s0} to {s1}")
        for s, (e, se, n) in pts:
            if s <= deep and e > 0.02 + 3 * se:
                print(f"  !! {g}: error {e:.3f} at deep sub-threshold sigma {s}")
        if v1 and isinstance(g, int) and g in v1:
            rows = []
            for s, (e, se, n) in pts:
                ev1 = interp(v1[g], K * s)
                if ev1 is not None:
                    rows.append(f"{s:.4g}->{K * s:.4g}: v2 {e:.3f} / v1 {ev1:.3f}")
            if rows:
                print(f"     rescaling check d={g}: " + "; ".join(rows))
    ds = sorted(g for g in groups if isinstance(g, int))
    for lo, hi in zip(ds, ds[1:]):
        for s in sorted(set(groups[lo]) & set(groups[hi])):
            (el, sl, _), (eh, sh, _) = groups[lo][s], groups[hi][s]
            if 0.01 < el < 0.15 and eh > el + 3 * math.hypot(sl, sh):
                print(f"  !! d={hi} worse than d={lo} at sigma {s} below the knee: "
                      f"{eh:.3f} vs {el:.3f}")


def main():
    tab, tags = load("mem_nb_v2/*.json", lambda j: (j["d"], j["sig_0"]), "n_ok")
    check("memory, fixed aspect ratio, noiseless boundary", tab, tags)
    tab, tags = load("mem_1000_v2/*.json", lambda j: (j["d"], j["sig_0"]), "n_ok")
    check("memory L=10", tab, tags, v1_curve(os.path.join(RES, "mem_1000_success.csv"), "success"))
    tab, tags = load("cnot_1000_v2/*.json", lambda j: (j["d"], j["sig_0"]), "n00")
    check("CNOT joint", tab, tags, v1_curve(os.path.join(RES, "cnot_1000_success.csv"), "joint_fid"))
    for kind, axis in (("H", "XZ"), ("H", "ZX"), ("HH", "XX")):
        tab, tags = load("hbs_arch_v2/chunks/*.json",
                         lambda j: (j["d"], j["sig_0"]) if (j["kind"], j["axis"]) == (kind, axis) else None,
                         "successes")
        check(f"arch {kind} {axis}", tab, tags)
    for L, b in ((7, "Z"), (7, "X"), (11, "X")):
        tab, tags = load("hbs_ctrl_v2/*.json",
                         lambda j: (j["d"], j["sig_0"]) if (j["n_layers"], j["basis"]) == (L, b) else None,
                         "n_ok")
        check(f"control Id x{L} {b}->{b}", tab, tags)
    tab, tags = load("rebit_s_dual_v2/chunks/*.json", lambda j: (j["case"], j["sig_0"]), "successes")
    check("rebit S (dual, arch)", tab, tags)
    tab, tags = load("rebit_s_v2/chunks/*.json", lambda j: (j["case"], j["sig_0"]), "successes")
    check("rebit S controls", tab, tags)
    tab, tags = load("sq_v2/*.json", lambda j: (f"{j['gate']} d{j['d']}", j["sig_0"]), "n_ok")
    check("X-bar / Z-bar L=3", tab, tags)
    tab, tags = load("mem_layers_v2/*.json", lambda j: (f"L{j['n_layers']}", j["sig_0"]), "n_ok")
    check("depth sweep d=12", tab, tags)


if __name__ == "__main__":
    main()
