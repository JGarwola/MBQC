"""F-target both-strands arch dislocation Hadamard.

This is the building block of the arch-closure dualized rebit S. The
half-cell shift is applied to BOTH dual defect tubes of the I/R rebit,
and the two converted lines are closed with an arch, exactly like the
V-target both-strands arch Hadamard.

Construction: the tube template is emitted by the PRODUCTION model
(`Hadamard_dislocation_bothstrands(closure="arch")`, stim-verified for
V targets by `_dbg_hbothstrands_walkback.py`) and the ENTIRE experiment
-- every tube AND the hcut parameters -- is shifted by -(1/2,1/2,1/2)
(the RHG self-duality), the same dualization move as
`test_hcut_braidback_ftarget.py`:

  - target input pair: F-tubes (2.5,1.5) & (2.5,3.5), BOTH crossing the
    dual cut y_L = yhi'+1 = 4.5, z_c = 1.5 (core beyond both holes);
  - both converted PRIMAL (V) legs rise and are CLOSED INTO EACH OTHER
    by the bulk closing bridge (pair annihilation -- the core is never
    touched, so the F-side X-type core-boundary leak channel of the
    single-strand F-H has no line to travel);
  - the closed V-loop lies in the y = const... x = x_t'+1/2 plane; the
    linking fresh F pair is X-SEPARATED at ymid' = ylo'+1, its creation
    bridge piercing the loop once;
  - two-stage walk-back ABOVE the arch returns the qubit to BOTH home
    columns. The single-strand F-target H has to leave its fresh pair
    displaced, because its X-type pair chain condenses through the
    I/O-terminated converted partner. Here no such partner exists.

Expected: F-HADAMARD on the HOME columns --
  Zbar_in -> Xbar_ff (X-chain between the home holes)  det {Z} only,
  Xbar_in -> Zbar_ff (Z-ring around a home hole)       det {X} only.
Control: dropping the closing bridge (loop left open) must DECOHERE.

Run:  python3 verification/_dbg_hbs_arch_ftarget.py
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
from _dbg_dislocation_group import output_group, in_span, pretty, rank_gf2
from _dbg_extract_image import intersection, greedy_min_weight
from _dbg_hcut import run_sim


def model_spec_dual(s1, s2, cap_arc=False):
    """Emit the production V-target arch template, then dualize by the
    global -(1/2,1/2,1/2) shift (tubes AND cut). Returns
    (tubes, y_L, z_c, s3, holes_pre) with holes_pre the two HOME hole
    columns in the dual (pre) frame."""
    m = MBQC_3D_cluster_state(s1, s2, 1)
    m.Id(0); m.Id(0)
    m.Hadamard_dislocation_bothstrands(0, closure="arch")
    m.Id(0)
    dl = m._dislocation
    s3 = m.layer
    tubes_v = dl["tubes"]
    if cap_arc:
        zcap = dl["z_c"] + 2.5            # arch closing bridge row
        tubes_v = [t for t in tubes_v
                   if not (np.isclose(t[2], zcap) and np.isclose(t[3], zcap))]
    tubes = []
    for (cx, cy, zlo, zhi) in tubes_v:
        zlo_ = 0.0 if np.isclose(zlo, 0) else zlo - 0.5
        zhi_ = float(s3) if zhi is None else zhi - 0.5
        tubes.append((cx - 0.5, cy - 0.5, zlo_, zhi_))
    coords = [c for i, c in m.qubits_index_coordinates if i == 0]
    holes_pre = [(x - 0.5, y - 0.5) for (x, y) in coords]
    return tubes, dl["y_L"] - 0.5, dl["z_c"] - 0.5, s3, holes_pre


def _vec(outs, pos, spec):
    pos2id = {tuple(round(float(c), 4) for c in p): n for n, p in pos.items()}
    idx = {q: i for i, q in enumerate(outs)}
    n_out = len(outs)
    v = np.zeros(2 * n_out, dtype=np.uint8)
    for xyz, pauli in spec:
        n = pos2id.get(tuple(round(float(c), 4) for c in xyz))
        if n is None or n not in idx:
            return None
        if pauli in ("X", "Y"):
            v[idx[n]] ^= 1
        if pauli in ("Z", "Y"):
            v[n_out + idx[n]] ^= 1
    return v


def payload_candidates(holes_pre, zo):
    """Home-pair logical candidates on the displaced readout plane
    (post = pre - (1/2,1/2) for f>0 nodes, cf. test_hcut_braidback_ftarget:
    fresh tubes (3.5,1.5)/(3.5,2.5) -> posts (3,1)/(3,2))."""
    (xp, y1), (_, y2) = [(x - 0.5, y - 0.5) for (x, y) in holes_pre]
    ylo_, yhi_ = min(y1, y2), max(y1, y2)
    chain = [((xp, ylo_ + 0.5 * k, zo), "X")
             for k in range(1, int(round(2 * (yhi_ - ylo_))))]
    ring_lo = [((xp, ylo_ - 0.5, zo), "Z"), ((xp, ylo_ + 0.5, zo), "Z"),
               ((xp - 0.5, ylo_, zo), "Z"), ((xp + 0.5, ylo_, zo), "Z")]
    ring_hi = [((xp, yhi_ - 0.5, zo), "Z"), ((xp, yhi_ + 0.5, zo), "Z"),
               ((xp - 0.5, yhi_, zo), "Z"), ((xp + 0.5, yhi_, zo), "Z")]
    return {"Xff home chain": chain,
            "Zff ring@lo": ring_lo,
            "Zff ring@hi": ring_hi}


def run_case(name, s1, s2, expect, cap_arc=False):
    tubes, y_L, z_c, s3, holes_pre = model_spec_dual(s1, s2, cap_arc=cap_arc)
    G, _ = build_dislocation_lattice_hcut(
        s1, s2, s3, y_L=y_L, z_c=z_c, w=1, tube_columns=tubes,
        core_mode="keep-stretched", return_meta=True)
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
    n_coh = rank_gf2(groups["X"]) - rank_gf2(np.asarray(inter))

    zo = s3 - 0.5
    pats = {}
    for cname, spec in payload_candidates(holes_pre, zo).items():
        v = _vec(outs, pos, spec)
        pats[cname] = None if v is None else \
            {inb for inb in ("X", "Z") if in_span(groups[inb], v)}
    chain_pat = pats.get("Xff home chain")
    ring_hits = [c for c in pats
                 if c.startswith("Zff") and pats[c] == {"X"}]
    ring_det = any(pats.get(c) == {"X", "Z"} for c in
                   ("Zff ring@lo", "Zff ring@hi"))
    # NOTE n_coh: unlike the single-strand F-target H (n_coh=2: payload +
    # the input-toggled boundary spectator of the I/O-open dual partner),
    # the arch geometry converts BOTH tubes -- no I/O-open converted
    # partner, no toggled spectator -- so the clean count is n_coh=1.
    # Coherence of BOTH images is certified by the det patterns
    # (chain {Z} = img(Zbar), ring {X} = img(Xbar)), not by n_coh.
    if chain_pat == {"Z"} and ring_hits and n_coh >= 1:
        verdict = "F-HADAMARD (Zbar->Xff home, Xbar->Zff home)"
    elif chain_pat == {"X", "Z"} and not ring_hits:
        verdict = "PAYLOAD DECOHERED (fresh X-reprep)"
    elif n_coh == 0:
        verdict = "PAYLOAD DECOHERED"
    elif chain_pat in (set(), None) and not ring_hits:
        verdict = "identity-class (payload not on home pair)"
    else:
        verdict = (f"unclassified (chain={sorted(chain_pat or ())}, "
                   f"ring_hits={ring_hits}, n_coh={n_coh})")
    ok = expect in verdict
    print(f"[{name}] {verdict}  n_coh={n_coh}  => "
          f"{'PASS' if ok else 'FAIL (expected ' + expect + ')'}")
    for cname, p in pats.items():
        print(f"   cand {cname:16s} det in "
              f"{sorted(p) if p is not None else 'SKIP (support missing)'}")
    for a, b, tag in ((groups["X"], groups["Z"], "X"),
                      (groups["Z"], groups["X"], "Z")):
        seen = b
        shown = 0
        for row in a:
            if not in_span(seen, row):
                g = greedy_min_weight(row, inter)
                print(f"   {tag}bar_in image (w{int(g.sum())}): "
                      + pretty(g, outs, pos))
                seen = np.vstack([seen, row])
                shown += 1
                if shown >= 2:
                    break
    return ok


if __name__ == "__main__":
    ok = True
    ok &= run_case("d=6 F-target ARCH (walked back)", 6, 6, "F-HADAMARD")
    ok &= run_case("d=6 no-closing-bridge control", 6, 6, "DECOHERED",
                   cap_arc=True)
    ok &= run_case("d=9 F-target ARCH (walked back)", 6, 9, "F-HADAMARD")
    print("ALL PASS" if ok else "FAILURES PRESENT")
