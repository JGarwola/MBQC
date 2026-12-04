"""Horizontal-cut dislocation experiments (Fig-5 orientation).

Lattice: build_dislocation_lattice_hcut(s1=s2=6, z_top=6, y_L=3, z_c=2).
Readout: the single flat post-plane z = 5.5 (uniformly displaced upper
half — NO step edge). Input plane z=0 standard.

Scenarios:
  control-material : both tubes follow the material (pre-columns (3,2),
                     (3,4) full height). Both site-type in the displaced
                     readout frame -> expect coherent (identity-in-frame).
  hadamard         : upper tube (3,4) follows material (V-in-frame);
                     lower tube (3,2) runs STRAIGHT in absolute position
                     across the slit W: pre (3,2) for z<=z_c, then the
                     displaced frame's dual column pre (3.5,2.5) for
                     z>=z_c+1 (post (3,2,z-1/2): the same absolute
                     column). Mixed pair in the readout frame -> the
                     Hadamard defect. Expect coherent with swapped ops.
  hadamard-cm      : the "hadamard" routing with core_mode="remove-qubits".

A junction control (straight-absolute routing without a dislocation) is
not run here. Without the dislocation, a worldline V->F junction is a
measure-and-reprepare channel.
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
from _dbg_dislocation_group import analyze
import stim

S1 = S2 = 6
Z_TOP = 6
Y_L, Z_C, W = 3, 2, 1


def build(tubes, core_mode="drop-edges"):
    G, meta = build_dislocation_lattice_hcut(
        S1, S2, Z_TOP, y_L=Y_L, z_c=Z_C, w=W, tube_columns=tubes,
        core_mode=core_mode, return_meta=True)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n, p in pos.items() if np.isclose(p[2], Z_TOP - 0.5)
               and G.nodes[n]["f"] > 1e-9]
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
    return sim


SCENARIOS = {
    "control-material": [(3, 2), (3, 4)],
    "hadamard": [(3, 4), (3, 2, 0, Z_C), (3.5, 2.5, Z_C + 1, Z_TOP)],
    "hadamard-cm": [(3, 4), (3, 2, 0, Z_C), (3.5, 2.5, Z_C + 1, Z_TOP)],
}
MODES = {"control-material": "drop-edges", "hadamard": "drop-edges",
         "hadamard-cm": "remove-qubits"}

if __name__ != "__main__":
    picks = []
else:
    picks = sys.argv[1:] or list(SCENARIOS)
for name in picks:
    tubes = SCENARIOS.get(name)
    if tubes is None:
        print(f"unknown scenario '{name}'")
        continue
    print("=" * 70)
    G, meta, pos, outputs = build(tubes, core_mode=MODES[name])
    print(f"[{name}] nodes {G.number_of_nodes()} merged {len(meta['merged'])}"
          f" core-dropped {meta['n_core_dropped']}"
          f" removed {meta['n_removed']}")
    analyze(G, pos, outputs,
            lambda inb: run_sim(G, pos, outputs, inb, 1234),
            label=name, n_show=2)
