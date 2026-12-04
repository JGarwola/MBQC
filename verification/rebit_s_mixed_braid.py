"""Mixed-sublattice braid: the paper's Fig-4 CNOT configuration (stim, p=0).

arXiv:2412.09781v3 SS3.3/Fig.4: the coherent (CSS, both-sector) braided
CNOT is a knot between a PRIMAL line and a DUAL (red) line, i.e. the two
logical qubits live on opposite sublattices during the braid — the dual
line is an OPEN worldline (I/O-terminated), not a closed measured ring.
The all-V braids close and reopen a dual ring, which measures and
destroys the Z sector. This experiment tests the mixed configuration
directly.

Register: q0 = V-encoded (primal holes (3,2),(3,4), straight);
          q1 = F-encoded (dual holes (6.5,1.5),(6.5,3.5)).
Geometries:
  control: both straight -> expect Id (x) Id, both sectors coherent.
  braid:   q1's hole A worldline detours around q0's hole (3,2)
           (west at y=1.5, north step, back east at y=2.5 through the
           gap between q0's holes; projection winds around (3,2) once).

Per-qubit input toggles (z=0 plane split at x=4.75) give four groups
G[b0,b1]; image extraction (Zassenhaus + greedy min-weight) yields the
transported Heisenberg images of each toggled input logical. A coherent
entangling gate shows JOINT-support images; measure-reprep shows a
missing sector.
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
X_SPLIT = 4.75          # input-plane ownership: q0 west, q1 east

Q0 = [(3, 2), (3, 4)]                       # V holes, straight
Q1_B = [(6.5, 3.5)]                          # F hole B, straight (both geoms)
Q1_A_STRAIGHT = [(6.5, 1.5)]
# hole A braid: west at y=1.5 (z-links 0..2, x-links at z=2.5), rise at
# (2.5,1.5), y-step, back east at y=2.5 (z=4.5), up at (6.5,2.5).
Q1_A_BRAID = [
    (6.5, 1.5, 0, 2),
    (6, 1.5, 2.5, 2.5), (5, 1.5, 2.5, 2.5), (4, 1.5, 2.5, 2.5),
    (3, 1.5, 2.5, 2.5),
    (2.5, 1.5, 3, 4),
    (2.5, 2, 4.5, 4.5),
    (3, 2.5, 4.5, 4.5), (4, 2.5, 4.5, 4.5), (5, 2.5, 4.5, 4.5),
    (6, 2.5, 4.5, 4.5),
    (6.5, 2.5, 5, 6),
]

# unlinked control: same detour shape, but BOTH runs at y=4.5/5.5 (north
# of q0's holes) - projection winds around nothing of q0.
Q1_A_UNLINKED = [
    (6.5, 1.5, 0, 2),
    (6, 1.5, 2.5, 2.5), (5, 1.5, 2.5, 2.5), (4, 1.5, 2.5, 2.5),
    (3, 1.5, 2.5, 2.5),
    (2.5, 1.5, 3, 4),
    (2.5, 1, 4.5, 4.5),
    (3, 0.5, 4.5, 4.5), (4, 0.5, 4.5, 4.5), (5, 0.5, 4.5, 4.5),
    (6, 0.5, 4.5, 4.5),
    (6.5, 0.5, 5, 6),
]

GEOMS = {
    "control": Q0 + Q1_A_STRAIGHT + Q1_B,
    "braid":   Q0 + Q1_A_BRAID + Q1_B,
    "unlinked": Q0 + Q1_A_UNLINKED + Q1_B,
}

# ── membership truth table ──────────────────────────────────────────────────
# candidate output operators for the braid geometry (pair A'=(6.5,2.5),
# B=(6.5,3.5)); specs as ((x,y,z), P) lists.
def _xs(*xyz):
    return [((x, y, 6.0), "X") for (x, y) in xyz]


def _zs(*xyz):
    return [((x, y, 6.0), "Z") for (x, y) in xyz]


CAND_BRAID = {
    "X0 (loop@(3,2))": _xs((0.5, 2), (3.5, 2), (1, 1.5), (1, 2.5),
                           (2, 1.5), (2, 2.5), (3, 1.5), (3, 2.5)),
    "Z0 (chain)":      _zs((3, 2.5), (3, 3.5)),
    "X1 (chain A'-B)": _xs((6.5, 3)),
    "Z1 (loop@both)":  _zs((6.5, 2), (6.5, 4), (6, 2.5), (6, 3.5),
                           (7, 2.5), (7, 3.5)),
}
CAND_BRAID["X0X1"] = CAND_BRAID["X0 (loop@(3,2))"] + CAND_BRAID["X1 (chain A'-B)"]
CAND_BRAID["Z0Z1"] = CAND_BRAID["Z0 (chain)"] + \
    _zs((6.5, 2), (6.5, 3), (6, 2.5), (7, 2.5))   # Z0 x loop@A'

# expected det patterns over configs (b0,b1) for CNOT(control=1,target=0):
#   X0 -> X0        : det iff b0=X            -> {XX, XZ}
#   Z0 -> Z0Z1      : Z0 alone det iff never? U^dag Z0 U = Z0Z1 -> Z0 det iff
#                     input has Z0Z1 -> {ZZ}; Z0Z1 det iff input Z0 -> {ZX,ZZ}
#   X1 -> X0X1      : X1 det iff input X0X1 -> {XX}; X0X1 det iff input X1
#                     -> {XX, ZX}
#   Z1 -> Z1        : det iff b1=Z            -> {XZ, ZZ}
EXPECT_CNOT_1TO0 = {
    "X0 (loop@(3,2))": {("X", "X"), ("X", "Z")},
    "Z0 (chain)":      {("Z", "Z")},
    "X1 (chain A'-B)": {("X", "X")},
    "Z1 (loop@both)":  {("X", "Z"), ("Z", "Z")},
    "X0X1":            {("X", "X"), ("Z", "X")},
    "Z0Z1":            {("Z", "X"), ("Z", "Z")},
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
    print("\n======== braid membership truth table ========", flush=True)
    G, pos, outs, grp = groups_for("braid")
    ok = True
    for name, spec in CAND_BRAID.items():
        pat = set()
        for cfg, sub in grp.items():
            v = member(sub, outs, pos, spec)
            if v is None:
                print(f"  {name:18s} SKIP (support missing)")
                break
            if in_span(sub, v):
                pat.add(cfg)
        else:
            exp = EXPECT_CNOT_1TO0[name]
            verdict = "match" if pat == exp else f"MISMATCH (expect {sorted(exp)})"
            ok &= pat == exp
            print(f"  {name:18s} det in {sorted(pat)}  -> {verdict}")
    verdict = ("PASS: coherent CNOT(control=q1_F, target=q0_V), both sectors"
               if ok else "FAIL")
    print(f"  => {verdict}")
    return ok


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
