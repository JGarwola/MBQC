"""F-target dislocation Hadamard with braid-back (stim, p=0).

This is the dual mirror of the V-target hcut braid-back Hadamard. It is
the F-target H used by the dualized rebit-S design (see
`rebit_s_mirror_braid.py`).

Construction: the ENTIRE experiment, tube template AND hcut parameters,
is the V-target one shifted by -(1/2,1/2,1/2) (the RHG self-duality).
The builder `build_dislocation_lattice_hcut` is position-based, so the
same code hosts the dual cut. It is y_L=2.5, z_c=1.5 (a half-integer cut
is the DUAL sector's seamless slit).

  - target input pair: F-tubes (2.5,1.5) & (2.5,3.5) straddling L.
  - upper line (2.5,3.5): material-following through the wedge
    (plaquette-in-frame).
  - lower line (2.5,1.5): F up to the cut, then the V-ARC:
    straight-absolute continuation pre (3,2) rising to pre z=3.5,
    x-run at pre (3.5,2,4), descending at pre (4,2), ANNIHILATING ON
    THE CORE via the jog (4,2.5,2).
  - fresh in-frame F-pair: material dual columns (3.5,1.5)+(3.5,2.5)
    opened by the bridge (3.5,2,2.5), THREADING the V-arc once.
  - readout: the flat displaced-frame plane z_top - 1/2 (f > 0).

Expected results (5 cases, all must PASS):
  canonical and non-terminal (+2 memory layers): F-HADAMARD with n_coh=2.
      Zbar_in -> w1 X(3,1.5) on the fresh-pair chain qubit, det {Z} only.
      Xbar_in -> w4 Z-ring around the UPPER fresh hole (3,2), det {X}
      only. The X-image is dressing-free (unlike the V-target's
      Z-dressed mixed readout). The compact ring@hi is the exact rep.
  capped-arc control (arc ends in the bulk, no core jog): PAYLOAD
      DECOHERED. The fresh pair is X-reprepared (Xff chain det {X,Z})
      and the payload is lost. This is the honest reprep discrimination.
  unlinked control: PAYLOAD DECOHERED (fresh pair inert, core-boundary
      leak). The payload leaks along the CORE LINE to the window's
      X-condensing side boundary. In the F orientation the converted
      ring is X-type on the core. In the V orientation it is Z-type and
      survives, so the V-target unlinked control is identity-class
      instead. This is the one boundary asymmetry of the mirror.
  no-fresh probe (no fresh pair at all): PAYLOAD DECOHERED with
      n_coh=1. It confirms that the unlinked leak is in the arc/core
      and is not caused by the inert pair.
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
from _dbg_dislocation_group import output_group, in_span, pretty
from _dbg_extract_image import intersection, greedy_min_weight
from _dbg_hcut import run_sim          # basis-toggled z=0 inputs; no Z_C use

S1 = S2 = 6
Y_L, Z_C, W = 2.5, 1.5, 1              # dual cut = original -(1/2,1/2,1/2)

ARC = [(2.5, 1.5, 0, 1.5),             # lower F below the cut
       (3, 2, 2.5, 3.5),               # V-leg up (converted line)
       (3.5, 2, 4, 4),                 # V-bridge
       (4, 2, 2.5, 3.5),               # V-leg down
       (4, 2.5, 2, 2)]                 # jog: annihilate ON the core


def fresh(x, z_top):
    return [(x, 1.5, 2.5, z_top), (x, 2.5, 2.5, z_top), (x, 2, 2.5, 2.5)]


def _vec(outs, pos, spec):
    """symplectic [X|Z] vector for a ((x,y,z),P) spec list, or None."""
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


def payload_candidates(zo):
    """Payload output candidates at readout plane z=zo.

    Fresh F pair posts: holes (3,1),(3,2); chain qubit (3,1.5).
    Upper (partner) line post: (2,3)."""
    xff = [((3, 1.5, zo), "X")]                       # X-bar_ff (chain)
    ring_lo = [((3, 0.5, zo), "Z"), ((3, 1.5, zo), "Z"),
               ((2.5, 1, zo), "Z"), ((3.5, 1, zo), "Z")]
    ring_hi = [((3, 1.5, zo), "Z"), ((3, 2.5, zo), "Z"),
               ((2.5, 2, zo), "Z"), ((3.5, 2, zo), "Z")]
    dress = [((2.5, 2, zo), "X"), ((2, 2.5, zo), "X")]
    cands = {"Xff (fresh chain)": xff,
             "Zff ring@lo": ring_lo,
             "Zff ring@hi": ring_hi,
             "Zff ring@lo+dress": ring_lo + dress,
             "Zff ring@hi+dress": ring_hi + dress}
    return cands


def run_case(name, z_top, tubes, expect):
    G, _ = build_dislocation_lattice_hcut(
        S1, S2, z_top, y_L=Y_L, z_c=Z_C, w=W, tube_columns=tubes,
        core_mode="keep-stretched", return_meta=True)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n, p in pos.items() if np.isclose(p[2], z_top - 0.5)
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
    from _dbg_dislocation_group import rank_gf2
    # number of independent coherent (input-dependent) classes
    n_coh = rank_gf2(groups["X"]) - rank_gf2(np.asarray(inter))

    # payload candidate membership over the two input configs
    zo = z_top - 0.5
    pats = {}
    for cname, spec in payload_candidates(zo).items():
        v = _vec(outs, pos, spec)
        if v is None:
            pats[cname] = None
            continue
        pats[cname] = {inb for inb in ("X", "Z")
                       if in_span(groups[inb], v)}
    xff_pat = pats.get("Xff (fresh chain)")
    zff_hits = [c for c in pats
                if c.startswith("Zff") and pats[c] == {"X"}]

    # verdict on the PAYLOAD sector (spectator boundary-chain class of the
    # dual upper line is counted by n_coh but never matches the payload
    # candidates). The two n_coh==1 failure modes are discriminated by
    # WHICH fresh-pair operator is deterministic (dets in both configs):
    #   capped  : Xff chain det {X,Z}  -> fresh pair X-bar-REPREP'd
    #   unlinked: Zff rings det {X,Z}  -> fresh pair INERT (born state);
    #             the payload leaks via the core line to the X-condensing
    #             side boundary (the F-orientation's converted ring is
    #             X-type on the core -- the V-orientation's is Z-type and
    #             survives, hence the V-target's identity-class verdict)
    ring_det = any(pats.get(c) == {"X", "Z"} for c in
                   ("Zff ring@lo", "Zff ring@hi"))
    if xff_pat == {"Z"} and zff_hits and n_coh == 2:
        verdict = "F-HADAMARD (Zbar->Xff, Xbar->Zff)"
    elif n_coh <= 1 and xff_pat == {"X", "Z"}:
        verdict = "PAYLOAD DECOHERED (fresh X-reprep)"
    elif n_coh <= 1 and ring_det:
        verdict = "PAYLOAD DECOHERED (fresh inert; core-boundary leak)"
    elif n_coh <= 1:
        verdict = "PAYLOAD DECOHERED"
    elif xff_pat in (set(), None) and not zff_hits:
        verdict = "identity-class (payload not routed to fresh pair)"
    else:
        verdict = f"unclassified (Xff={sorted(xff_pat or ())}, " \
                  f"zff_hits={zff_hits}, n_coh={n_coh})"
    ok = expect in verdict
    print(f"[{name}] {verdict}  n_coh={n_coh}  => "
          f"{'PASS' if ok else 'FAIL (expected ' + expect + ')'}")
    for cname, p in pats.items():
        print(f"   cand {cname:18s} det in "
              f"{sorted(p) if p is not None else 'SKIP (support missing)'}")
    # multi-row extraction for the record (spectator + payload cosets):
    # take up to 2 rows independent over span(b) + previously shown rows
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
    ok &= run_case("F-H braid-back (canonical)", 6,
                   [(2.5, 3.5)] + ARC + fresh(3.5, 6), "F-HADAMARD")
    ok &= run_case("F-H + 2 memory layers (non-terminal)", 8,
                   [(2.5, 3.5)] + ARC + fresh(3.5, 8), "F-HADAMARD")
    ok &= run_case("unlinked control", 6,
                   [(2.5, 3.5)] + ARC + fresh(4.5, 6),
                   "PAYLOAD DECOHERED (fresh inert; core-boundary leak)")
    ok &= run_case("capped-arc control (no core jog)", 6,
                   [(2.5, 3.5)] + ARC[:-1] + fresh(3.5, 6),
                   "PAYLOAD DECOHERED (fresh X-reprep)")
    # leak-mechanism probe: NO fresh pair at all -- if the payload still
    # decoheres, the unlinked leak is in the arc/core (not caused by the
    # inert pair itself)
    ok &= run_case("no-fresh probe (leak mechanism)", 6,
                   [(2.5, 3.5)] + ARC, "PAYLOAD DECOHERED")
    print("ALL PASS" if ok else "FAILURES PRESENT")
