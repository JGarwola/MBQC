"""Mirrored mixed-sublattice braid: V worldline winding an F hole (stim, p=0).

Dualized counterpart of `rebit_s_mixed_braid.py` (the paper's Fig-4
knot), built for the dualized rebit-S design (computational rebit j
PRIMAL, shared I/R rebit permanently DUAL). Every tube coordinate is
shifted by -(1/2,1/2,1/2) from rebit_s_mixed_braid.py (the lattice
self-duality shift), so the primal/dual roles of the two registers are
exchanged.

Register: q0 = F-encoded (dual holes (2.5,1.5),(2.5,3.5), straight);
          q1 = V-encoded (primal holes (6,1),(6,3)).
Geometries:
  control:  both straight -> expect Id (x) Id, both sectors coherent.
  braid:    q1's hole A worldline detours around q0's dual hole
            (2.5,1.5) (west at y=1, north step, back east at y=2;
            projection winds around (2.5,1.5) once). Hole A ends MOVED
            to (6,2).
  unlinked: same detour shape stepping SOUTH to y=0 (winds nothing).

The question this experiment answers is which qubit is the CNOT control.
  Hypothesis A (sublattice rule, predicted by the chain-picks-up-loop
      calculus: X-bar is chain-type only for F qubits, so only the F
      qubit's X can spread): CNOT(control=q0_F stationary, target=q1_V
      mover) -- the F qubit is the control ALWAYS, motion irrelevant.
  Hypothesis B (mover rule): CNOT(control=q1_V mover, target=q0_F).
The membership truth table below scores both; `truth` prints the verdict.

Expected result (stim, p=0): Hypothesis A passes 6/6. The mixed braid's
CNOT control is fixed by SUBLATTICE (dual = control, primal = target),
independent of which worldline does the winding. The unlinked control
degrades to Id (x) Id, because winding, not proximity, makes the gate.
The straight-straight control is coherent Id (x) Id.

CONSEQUENCE for the dualized rebit-S (j primal, I/R dual): the native
braid is C = CNOT_{I/R -> j}, NOT the CNOT_{j -> I/R} that S needs, so
the dualized composite is
    S^RE_j = H_j ; C ; H_IR ; C ; [H_j ; H_IR terminal]
(time order left to right; derived via CZ = H_j C H_j and
CNOT_{j->IR} = (H_j H_IR) C (H_IR H_j)): TWO mid-circuit primal
dislocation-H's on j (native) + ONE mid-circuit F-TARGET H on I/R
(test_hcut_braidback_ftarget.py) + terminal pair absorbed into
readout/frame. The
F-target H is fundamental, not an artifact of gate ordering: the rebit
complex structure J = XZ is real-basis-independent (O J O^T = +/-J for
any real orthogonal O), so c-J always needs a c-X onto the I/R rebit,
and c-X onto a DUAL qubit cannot be composed from CNOT_{IR->j} + primal
H's alone.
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
import stim
from utils.dislocation_lattice import build_dislocation_lattice
from _dbg_dislocation_group import output_group, in_span, pretty
from _dbg_extract_image import intersection, greedy_min_weight

S1, S2, ZT = 9, 6, 6
X_SPLIT = 4.25          # input-plane ownership: q0 west, q1 east

Q0F = [(2.5, 1.5), (2.5, 3.5)]              # F holes, straight
Q1_B = [(6, 3)]                              # V hole B, straight (both geoms)
Q1_A_STRAIGHT = [(6, 1)]
# hole A braid (all coords = original dual path - (1/2,1/2,1/2)): west at
# y=1 (z-links 0..1.5, x-links at z=2), rise at (2,1), y-step north, back
# east at y=2 (z=4), up at (6,2).
Q1_A_BRAID = [
    (6, 1, 0, 1.5),
    (5.5, 1, 2, 2), (4.5, 1, 2, 2), (3.5, 1, 2, 2),
    (2.5, 1, 2, 2),
    (2, 1, 2.5, 3.5),
    (2, 1.5, 4, 4),
    (2.5, 2, 4, 4), (3.5, 2, 4, 4), (4.5, 2, 4, 4),
    (5.5, 2, 4, 4),
    (6, 2, 4.5, 6),
]

# unlinked control: same detour shape, but the return run at y=0 (south
# of q0's holes) - projection winds around nothing of q0.
Q1_A_UNLINKED = [
    (6, 1, 0, 1.5),
    (5.5, 1, 2, 2), (4.5, 1, 2, 2), (3.5, 1, 2, 2),
    (2.5, 1, 2, 2),
    (2, 1, 2.5, 3.5),
    (2, 0.5, 4, 4),
    (2.5, 0, 4, 4), (3.5, 0, 4, 4), (4.5, 0, 4, 4),
    (5.5, 0, 4, 4),
    (6, 0, 4.5, 6),
]

GEOMS = {
    "control": Q0F + Q1_A_STRAIGHT + Q1_B,
    "braid":   Q0F + Q1_A_BRAID + Q1_B,
    "unlinked": Q0F + Q1_A_UNLINKED + Q1_B,
}

# ── membership truth table ──────────────────────────────────────────────────
# candidate output operators for the braid geometry (q1 pair A'=(6,2),
# B=(6,3); q0 dual pair (2.5,1.5),(2.5,3.5)); specs as ((x,y,z), P) lists.
def _xs(*xyz):
    return [((x, y, 6.0), "X") for (x, y) in xyz]


def _zs(*xyz):
    return [((x, y, 6.0), "Z") for (x, y) in xyz]


# Per-SUBLATTICE pair conventions (validated on the control geometry's
# extracted images): F pair: X-bar = between-holes chain, Z-bar = loop
# around BOTH holes; V pair: X-bar = single-hole loop, Z-bar =
# between-holes chain (matching the original script's q0/q1 candidates).
CAND_BRAID = {
    "X0 (chain)":     _xs((2.5, 2), (2.5, 3)),
    "Z0 (loop@both)": _zs((2.5, 1), (2.5, 4), (2, 1.5), (2, 2.5),
                          (2, 3.5), (3, 1.5), (3, 2.5), (3, 3.5)),
    "X1 (loop@A')":   _xs((6, 1.5), (6, 2.5), (5.5, 2), (6.5, 2)),
    "Z1 (chain A'-B)": _zs((6, 2.5)),
}
# Joint candidates. NOTE: with BOTH F tubes
# I/O-open in this test geometry, the pair's two single-hole rings are
# INDEPENDENT Z-classes (each dets iff b0=Z; the whole west input plane
# is toggled, so every q0-side Z-class is prepared together). The braid
# picks up specifically the WOUND-hole ring L_A, so the Z0Z1 joint must
# be composed with L_A -- not loop@both, which differs by the unwound
# ring L_B and misses the XZ config (verified: loop@both+chain dets
# {ZZ} only; chain+L_A dets {XZ,ZZ} = the CNOT expectation). In a real
# register (U-connected pair) the two rings are one logical and the
# distinction disappears -- same artifact class as the original
# script's loop@A' choice.
CAND_BRAID["Z0Z1"] = CAND_BRAID["Z1 (chain A'-B)"] + \
    _zs((2.5, 1), (2.5, 2), (2, 1.5), (3, 1.5))   # Z1 x L_A(ring@wound)
CAND_BRAID["X0X1"] = CAND_BRAID["X0 (chain)"] + CAND_BRAID["X1 (loop@A')"]

# expected det patterns over configs (b0,b1):
# Hypothesis A -- CNOT(control=q0_F, target=q1_V):
#   X0 -> X0X1 : X0 det iff input X0X1 -> {XX}
#   Z0 -> Z0   : det iff b0=Z -> {ZX, ZZ}
#   X1 -> X1   : det iff b1=X -> {XX, ZX}
#   Z1 -> Z0Z1 : Z1 det iff input Z0Z1 -> {ZZ}
#   X0X1 -> X0 : det iff b0=X -> {XX, XZ}
#   Z0Z1 -> Z1 : det iff b1=Z -> {XZ, ZZ}
EXPECT_A = {
    "Z0 (loop@both)":  {("Z", "X"), ("Z", "Z")},
    "X0 (chain)":      {("X", "X")},
    "Z1 (chain A'-B)": {("Z", "Z")},
    "X1 (loop@A')":    {("X", "X"), ("Z", "X")},
    "Z0Z1":            {("X", "Z"), ("Z", "Z")},
    "X0X1":            {("X", "X"), ("X", "Z")},
}
# Hypothesis B -- CNOT(control=q1_V, target=q0_F):
EXPECT_B = {
    "Z0 (loop@both)":  {("Z", "Z")},
    "X0 (chain)":      {("X", "X"), ("X", "Z")},
    "Z1 (chain A'-B)": {("X", "Z"), ("Z", "Z")},
    "X1 (loop@A')":    {("X", "X")},
    "Z0Z1":            {("Z", "X"), ("Z", "Z")},
    "X0X1":            {("X", "X"), ("Z", "X")},
}


def member(grp, outs, pos, spec):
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


def truth_table_braid():
    print("\n======== mirror-braid membership truth table ========", flush=True)
    G, pos, outs, grp = groups_for("braid")
    pats = {}
    for name, spec in CAND_BRAID.items():
        pat = set()
        skip = False
        for cfg, sub in grp.items():
            v = member(sub, outs, pos, spec)
            if v is None:
                print(f"  {name:20s} SKIP (support missing)")
                skip = True
                break
            if in_span(sub, v):
                pat.add(cfg)
        if skip:
            continue
        pats[name] = pat
        if name not in EXPECT_A:      # diagnostic row, no expectation
            print(f"  {name:20s} det in {sorted(pat)}  [diag]")
            continue
        va = "A" if pat == EXPECT_A[name] else " "
        vb = "B" if pat == EXPECT_B[name] else " "
        print(f"  {name:20s} det in {sorted(pat)}  [{va}{vb}]"
              f"  (A expects {sorted(EXPECT_A[name])};"
              f" B expects {sorted(EXPECT_B[name])})")
    ok_a = all(pats.get(n) == e for n, e in EXPECT_A.items())
    ok_b = all(pats.get(n) == e for n, e in EXPECT_B.items())
    if ok_a:
        print("  => PASS hypothesis A: coherent CNOT(control=q0_F stationary,"
              " target=q1_V mover) -- control follows the DUAL sublattice")
    elif ok_b:
        print("  => PASS hypothesis B: coherent CNOT(control=q1_V mover,"
              " target=q0_F)")
    else:
        print("  => NEITHER hypothesis matches -- inspect images")
    return ok_a, ok_b


def run_sim(G, pos, outputs, b0, b1, seed):
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n_q))
    for u, v in G.edges():
        sim.cz(u, v)
    order = sorted((n for n in G.nodes() if n not in out_set),
                   key=lambda n: (pos[n][2],
                                  0 if G.nodes[n]["kind"] == "dual" else 1))
    for node in order:
        if np.isclose(pos[node][2], 0):
            basis = b0 if pos[node][0] <= X_SPLIT else b1
        else:
            basis = "X"
        if basis == "X":
            sim.h(node)
        sim.measure(node)
    return sim


def groups_for(geom, seed=1234):
    G = build_dislocation_lattice(S1, S2, ZT, y_d=None,
                                  tube_columns=GEOMS[geom])
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n in G.nodes() if np.isclose(pos[n][2], ZT)]
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    grp = {}
    for b0 in ("X", "Z"):
        for b1 in ("X", "Z"):
            sub, _ = output_group(
                run_sim(G, pos, outputs, b0, b1, seed), n_q, out_set)
            grp[(b0, b1)] = sub
    return G, pos, sorted(out_set), grp


def extract(grp_a, grp_b, outs, pos, tag, nmax=2):
    """rows of grp_a not in span(grp_b), min-weighted over intersection."""
    inter = intersection(grp_a, grp_b)
    got = []
    for row in grp_a:
        if not in_span(grp_b, row):
            got.append(greedy_min_weight(row, inter))
            if len(got) >= nmax:
                break
    for g in got:
        print(f"  {tag} image (w{int(g.sum())}): {pretty(g, outs, pos)}")
    if not got:
        print(f"  {tag} image: NONE (sector destroyed)")
    return got


def main(picks):
    for geom in picks:
        print(f"\n======== geometry: {geom} ========", flush=True)
        G, pos, outs, grp = groups_for(geom)
        print(f"{G.number_of_nodes()} nodes, {len(outs)} outputs")
        # q0 toggles (b1 fixed to X), q1 toggles (b0 fixed to X)
        extract(grp[("X", "X")], grp[("Z", "X")], outs, pos, "Xbar_0")
        extract(grp[("Z", "X")], grp[("X", "X")], outs, pos, "Zbar_0")
        extract(grp[("X", "X")], grp[("X", "Z")], outs, pos, "Xbar_1")
        extract(grp[("X", "Z")], grp[("X", "X")], outs, pos, "Zbar_1")
        # cross-check with the other fixed basis
        extract(grp[("X", "Z")], grp[("Z", "Z")], outs, pos, "Xbar_0|b1=Z")
        extract(grp[("Z", "Z")], grp[("X", "Z")], outs, pos, "Zbar_0|b1=Z")


if __name__ == "__main__":
    picks = sys.argv[1:] or ["control", "braid"]
    if "truth" in picks:
        truth_table_braid()
        picks = [p for p in picks if p != "truth"]
    if picks:
        main(picks)
