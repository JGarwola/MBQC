"""Stim verification of the stacked both-strands dislocation-H (H·H = Id).

Consumes the merged tube list emitted by two
`MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands` calls and mirrors
rhg_graph's builder call byte-for-byte (zhi None -> s3, no partner append
for the bothstrands variant, stack2 in the frame-position convention,
value - 1/2). In the stacked layout gate-1's home columns are capped at
cut-2, where they become gate-2's converting segments. Gate-2's own
converting tubes are dropped and `stack2_yz` is recorded.

Expected: coherent IDENTITY on the home columns (X̄_in -> pure-X image,
Z̄_in -> pure-Z image) at d=6 and d=9, for both closures. Control:
capping gate-2's closure (jog path / closing bridge) must DECOHERE.

Run:  python3 verification/_dbg_hbothstrands_stack.py
"""
# --- repo path setup -----------------------------------------------------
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

import sys, types
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import numpy as np
from utils.dislocation_lattice import build_dislocation_lattice_hcut
from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
from _dbg_dislocation_group import output_group, in_span, pretty
from _dbg_extract_image import intersection, greedy_min_weight
from _dbg_hcut import run_sim


def model_spec(s1, s2, pre_layers=2, post_layers=1, cap_gate2=False,
               closure="core", gap=0):
    m = MBQC_3D_cluster_state(s1, s2, 1)
    for _ in range(pre_layers):
        m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    for _ in range(gap):          # Id layers between the gates
        m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    for _ in range(post_layers):
        m.Id(0)
    dl = m._dislocation
    assert dl.get("variant") == "bothstrands"
    assert dl.get("n_gates") == 2 and dl.get("stack2_yz") is not None
    s3 = m.layer
    tubes = [(cx, cy, zlo, s3 if zhi is None else zhi)
             for (cx, cy, zlo, zhi) in dl["tubes"]]
    if cap_gate2:
        # decoherence control: drop gate-2's closure row (core: jog path at
        # z_c2+0.5; arch: closing bridge at z_c2+2.5), leaving its converted
        # lines capped rough in the bulk.
        zc2 = dl["stack2_yz"][1]
        zcap = zc2 + 0.5 if closure == "core" else zc2 + 2.5
        tubes = [t for t in tubes
                 if not (np.isclose(t[2], zcap)
                         and np.isclose(t[3], zcap))]
    return dl, tubes, s3


def run_case(name, s1, s2, expect, cap_gate2=False, closure="core", gap=0):
    dl, tubes, s3 = model_spec(s1, s2, cap_gate2=cap_gate2, closure=closure, gap=gap)
    _st = dl["stack2_yz"]
    G, _ = build_dislocation_lattice_hcut(
        s1, s2, s3, y_L=dl["y_L"], z_c=dl["z_c"], w=dl["w"],
        tube_columns=tubes, core_mode="keep-stretched",
        x_slab=dl["x_slab"],
        stack2=(_st[0] - 0.5, _st[1] - 0.5),
        return_meta=True)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    # outputs = the (doubly-)displaced image of the pre-s3 plane — select by
    # the `pre` node attribute, exactly as the pipeline readout does.
    outputs = [n for n, d in G.nodes(data=True)
               if np.isclose(d["pre"][2], s3) and d["f"] > 1e-9]
    out_set = set(outputs)
    outs = sorted(out_set)
    n_q = max(G.nodes()) + 1
    groups = {}
    for inb in ("X", "Z"):
        sim = run_sim(G, pos, outputs, inb, 1234)
        sub, _ = output_group(sim, n_q, out_set)
        groups[inb] = sub
    inter = intersection(groups["X"], groups["Z"])
    images = {}
    for a, b, tag in ((groups["X"], groups["Z"], "X"),
                      (groups["Z"], groups["X"], "Z")):
        images[tag] = None
        for row in a:
            if not in_span(b, row):
                images[tag] = greedy_min_weight(row, inter)
                break

    def ptype(v):
        if v is None:
            return "none"
        n = len(outs)
        nx_, nz = int(v[:n].sum()), int(v[n:].sum())
        return ("X" if nz == 0 else "Z" if nx_ == 0
                else "mixed" if nx_ >= nz else "mixed(Z-dom)")

    coh = images["X"] is not None and images["Z"] is not None
    tx, tz = ptype(images["X"]), ptype(images["Z"])
    if not coh:
        verdict = "DECOHERED"
    elif tx.startswith("X") and tz.startswith("Z"):
        verdict = "IDENTITY (Xbar->pure-X, Zbar->pure-Z)"
    elif tx.startswith("Z") and (tz.startswith("X") or tz == "mixed"):
        verdict = "hadamard-class"
    else:
        verdict = f"coherent, unclassified (X->{tx}, Z->{tz})"
    ok = expect in verdict
    print(f"[{name}] {verdict}  => "
          f"{'PASS' if ok else 'FAIL (expected ' + expect + ')'}")
    for tag in ("X", "Z"):
        if images[tag] is not None:
            print(f"   {tag}bar_in image (w{int(images[tag].sum())}): "
                  + pretty(images[tag], outs, pos))
    return ok


if __name__ == "__main__":
    ok = True
    ok &= run_case("d=6 stacked CORE closure (H.H)", 6, 6, "IDENTITY")
    ok &= run_case("d=6 stacked ARCH closure (H.H)", 6, 6, "IDENTITY",
                   closure="arch")
    ok &= run_case("d=6 stacked ARCH gate-2-capped control", 6, 6,
                   "DECOHERED", closure="arch", cap_gate2=True)
    ok &= run_case("d=9 stacked ARCH closure (H.H)", 6, 9, "IDENTITY",
                   closure="arch")
    print("ALL PASS" if ok else "FAILURES PRESENT")
