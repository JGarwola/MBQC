"""Stim verification of the production both-strands dislocation-H template.

Consumes the tube list emitted by
`MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands` (so what is
verified here is byte-identical to what rhg_graph builds for the
pipeline), mirrors the rhg_graph conversion (zhi None -> s3, variant gate
on the partner append), and classifies the transported Heisenberg images
on the displaced readout plane.

Expected: HADAMARD with the output logical on the HOME columns
(X̄_in -> Z-type on the home chain, Z̄_in -> X-type at the home holes),
at d=6 (s2=6, holes (3,2)/(3,4), y_L=5) and d=9 (s2=9, holes
(3,3)/(3,6), y_L=7). Control: dropping the jog path (arc capped in the
bulk) must DECOHERE.

Run:  python3 verification/_dbg_hbothstrands_walkback.py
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


def model_spec(s1, s2, pre_layers=2, post_layers=1, cap_arc=False,
               closure="core"):
    m = MBQC_3D_cluster_state(s1, s2, 1)
    for _ in range(pre_layers):
        m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure=closure)
    for _ in range(post_layers):
        m.Id(0)
    dl = m._dislocation
    s3 = m.layer
    tubes = [(cx, cy, zlo, s3 if zhi is None else zhi)
             for (cx, cy, zlo, zhi) in dl["tubes"]]
    if cap_arc:
        zc = dl["z_c"]
        # core closure: drop the jog path (z_c+0.5 row); arch closure: drop
        # the closing bridge (z_c+2.5 row) — either leaves the converted
        # lines capped rough in the bulk = the DECOHERED mode.
        zcap = zc + 0.5 if closure == "core" else zc + 2.5
        tubes = [t for t in tubes
                 if not (np.isclose(t[2], zcap)
                         and np.isclose(t[3], zcap))]
    # rhg_graph: partner_full NOT appended for the bothstrands variant
    assert dl.get("variant") == "bothstrands"
    return dl, tubes, s3


def run_case(name, s1, s2, expect, cap_arc=False, closure="core"):
    dl, tubes, s3 = model_spec(s1, s2, cap_arc=cap_arc, closure=closure)
    G, _ = build_dislocation_lattice_hcut(
        s1, s2, s3, y_L=dl["y_L"], z_c=dl["z_c"], w=dl["w"],
        tube_columns=tubes, core_mode="keep-stretched",
        x_slab=dl["x_slab"], return_meta=True)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n, p in pos.items() if np.isclose(p[2], s3 - 0.5)
               and G.nodes[n]["f"] > 1e-9]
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
    elif tx.startswith("Z") and (tz.startswith("X") or tz == "mixed"):
        verdict = "HADAMARD (Xbar->Z-type, Zbar->X-type)"
    elif tx.startswith("X") and tz.startswith("Z"):
        verdict = "identity-class"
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
    ok &= run_case("d=6 production template (walked back)", 6, 6, "HADAMARD")
    ok &= run_case("d=6 capped-arc control (no jog path)", 6, 6, "DECOHERED",
                   cap_arc=True)
    ok &= run_case("d=9 production template (walked back)", 6, 9, "HADAMARD")
    ok &= run_case("d=6 ARCH closure (walked back)", 6, 6, "HADAMARD",
                   closure="arch")
    ok &= run_case("d=6 ARCH no-closing-bridge control", 6, 6, "DECOHERED",
                   closure="arch", cap_arc=True)
    ok &= run_case("d=9 ARCH closure (walked back)", 6, 9, "HADAMARD",
                   closure="arch")
    print("ALL PASS" if ok else "FAILURES PRESENT")
