"""Stim verification of the ramp-wedge dislocation Hadamard
(paper §4.1.2 Fig. 5).

Lattice from dislocation_lattice.build_dislocation_lattice: block y > y_d
displaced by b = (-1/2,-1/2,+1/2) with ramp over z in [z_d, z_d+w], slit W
merged at {y=y_d, z > z_d+w}, core scar along L.

Target qubit tubes at (3,2) [exterior, stays a site hole] and (3,4)
[block: rides the ramp, exits as an F-column at post (2.5,3.5)] — the
mixed-type pair. Readout surface is stepped: exterior integer plane
z=z_top for y <= y_d, block plane z_top+1/2 above.

Logical-operator candidates (empirical scan — the wall-crossing fusion
junction is settled by which pair shows the coherent dichotomy):
  loop-type (X-star / plaquette-loop around a single hole)
  chain-type (lower-hole Z-chain fused across W into the block-pre chain)

Coherent H  <=>  X-input -> chain-type det (loop ev 0)
             AND Z-input -> loop-type det (chain ev 0).
Identity    <=>  X-input -> loop det.  Measure-reprep <=> same det
operator for BOTH inputs; decohered <=> nothing det.

Scenarios:
  control-plain : no dislocation — X-input must read X-star det (harness
                  regression against the standard memory).
  control-nocross: dislocation at y_d=5 (above both tubes) — memory must
                  survive untouched (X-star det).
  hadamard      : y_d=3 between the tubes (the Hadamard case).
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
from utils.dislocation_lattice import (build_dislocation_lattice, audit,
                                 burgers_circuit_check)

S1 = S2 = 6
Z_TOP = 6
Z_D, W = 2, 1
TUBES = [(3, 2), (3, 4)]


def build(y_d, core_mode="drop-edges", tubes=TUBES):
    G, meta = build_dislocation_lattice(S1, S2, Z_TOP, y_d=y_d, z_d=Z_D,
                                        w=W, tube_columns=tubes,
                                        core_mode=core_mode,
                                        return_meta=True)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = []
    for n, p in pos.items():
        if np.isclose(p[2], Z_TOP + 0.5):
            outputs.append(n)                      # block readout plane
        elif np.isclose(p[2], Z_TOP) and (y_d is None or p[1] <= y_d + 1e-9):
            outputs.append(n)                      # exterior readout plane
    return G, meta, pos, outputs


def run_sim(G, pos, outputs, inb, seed):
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
        basis = inb if np.isclose(pos[node][2], 0) else "X"
        if basis == "X":
            sim.h(node)
        sim.measure(node)
    return sim, n_q


def make_op(pos2id, spec, n_q):
    """spec = list of ((x,y,z), 'X'|'Z'); returns stim.PauliString or None
    if a position is absent."""
    p = stim.PauliString(n_q)
    for xyz, pauli in spec:
        key = tuple(round(float(c), 4) for c in xyz)
        n = pos2id.get(key)
        if n is None:
            return None
        p[n] = pauli
    return p


def scan(label, y_d, candidates, shots=3, audit_first=False):
    print(f"=== {label} (y_d={y_d}) ===")
    G, meta, pos, outputs = build(y_d)
    if audit_first:
        audit(G, S1, S2, Z_TOP, y_d=y_d, z_d=Z_D, w=W)
        if y_d is not None:
            burgers_circuit_check(G, meta, y_d, Z_D, W)
    pos2id = {tuple(round(float(c), 4) for c in p): n for n, p in pos.items()}
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    ops = {}
    for name, spec in candidates.items():
        op = make_op(pos2id, spec, n_q)
        if op is None:
            print(f"  [{name}] SKIP — support position missing from lattice")
            continue
        bad = [i for i in range(n_q) if op[i] != 0 and i not in out_set]
        if bad:
            print(f"  [{name}] SKIP — support touches non-output nodes "
                  f"{[pos[b] for b in bad]}")
            continue
        ops[name] = op
    results = {}
    for inb in ("X", "Z"):
        sims = [run_sim(G, pos, outputs, inb, 1000 + r)[0]
                for r in range(shots)]
        for name, op in ops.items():
            evs = [float(s.peek_observable_expectation(op)) for s in sims]
            det = all(np.isclose(abs(v), 1) for v in evs)
            results[(inb, name)] = det
            print(f"  {inb}-input  {name:34s} ev={evs}"
                  f"  {'DET' if det else ''}")
    # dichotomy verdicts per candidate
    for name in ops:
        dx, dz = results[("X", name)], results[("Z", name)]
        tag = {(True, False): "det for X-input ONLY",
               (False, True): "det for Z-input ONLY",
               (True, True): "det for BOTH (trivial stabilizer / reprep)",
               (False, False): "never det"}[(dx, dz)]
        print(f"  -> {name}: {tag}")
    print()
    return results


# ── operator candidates ──────────────────────────────────────────────────────
zt, zb = float(Z_TOP), Z_TOP + 0.5

# pure V ops on the exterior plane (control scenarios; lower hole (3,2))
star_lower = [((2.5, 2, zt), "X"), ((3.5, 2, zt), "X"),
              ((3, 1.5, zt), "X"), ((3, 2.5, zt), "X")]
chain_VV = [((3, 2.5, zt), "Z"), ((3, 3.5, zt), "Z")]   # standard Zbar (3,2)-(3,4)

CONTROL_OPS = {
    "Xbar_V (star lower hole)": star_lower,
    "Zbar_V (chain between holes)": chain_VV,
}

# mixed ops (hadamard scenario): upper hole = block-pre (3,4) -> post (2.5,3.5)
# block-pre X-star around (3,4) at pre z=6 -> post nodes on the 6.5 plane
star_upper_pre = [((2.0, 3.5, zb), "X"), ((3.0, 3.5, zb), "X"),
                  ((2.5, 3.0, zb), "X"), ((2.5, 4.0, zb), "X")]
loop_upper_Z = [(xyz, "Z") for xyz, _ in star_upper_pre]
# wall-crossing chains: exterior Z-chain (3,2)->wall + block-pre chain
# (3,4)->wall (pre y-link (3,3.5,6) -> post (2.5,3,6.5)), junction variants
chain_base = [((3, 2.5, zt), "Z"), ((2.5, 3.0, zb), "Z")]
chain_XX = [((3, 2.5, zt), "Z"), ((2.5, 3.0, zb), "X")]
chain_jz = chain_base + [((3, 3, zb), "Z")]     # + wall z-link-type node
chain_jx = chain_base + [((3, 3, zb), "X")]
chain_XX_jz = chain_XX + [((3, 3, zb), "Z")]
chain_XX_jx = chain_XX + [((3, 3, zb), "X")]

HAD_OPS = {
    "Xstar lower hole (V, z=6)": star_lower,
    "Xstar upper hole (block-pre, z=6.5)": star_upper_pre,
    "Zloop upper hole (z=6.5)": loop_upper_Z,
    "chain Z|Z": chain_base,
    "chain Z|X": chain_XX,
    "chain Z|Z +Z(3,3)": chain_jz,
    "chain Z|Z +X(3,3)": chain_jx,
    "chain Z|X +Z(3,3)": chain_XX_jz,
    "chain Z|X +X(3,3)": chain_XX_jx,
}

if __name__ == "__main__":
    scan("control-plain (no dislocation)", None, CONTROL_OPS)
    scan("control-nocross (dislocation above both tubes)", 5, CONTROL_OPS,
         audit_first=True)
    scan("HADAMARD: dislocation between the tubes", 3, HAD_OPS,
         audit_first=True)
