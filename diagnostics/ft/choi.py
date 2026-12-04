"""Gauge-free logical channel of a braid at p = 0 (Choi state, Stim).

The pipeline's cluster state is simulated with every bulk qubit measured as
in the run, but the input plane z = 0 and the output plane are left
unmeasured. Their joint state is the Choi state of the logical channel. We
list every product of {Xbar_in(j), Xbar_out(j)} and of {Zbar_in(j),
Zbar_out(j)} that is deterministic. A CNOT shows Xo_c Xi_c Xi_t, Xo_t Xi_t
(and the Z mirror); a measured logical shows up as an input-only product,
a re-prepared one as an output-only product.

Usage: python diagnostics/ft/choi.py identity|legacy|ft --d 6 [--delta 1.5] [--s1-extra 3]
"""
import argparse
import itertools
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "verification"))
sys.path.insert(0, str(Path(__file__).parent))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import numpy as np
import stim

import cnot_ft  # noqa: F401  (fast scalar isclose)
from hadamard_logical_verifier import _logical_output_paulis
from utils.build_3d_circuit import (generate_RHG_graph_with_MBQC_circuit,
                                    get_measurement_pattern_from_MBQC_model)
from utils.MBQC_model_with_decoding import _MBQC_arangement_of_qubits


def choi(model, seed=1):
    s1, s2, N, s3 = model.s1, model.s2, model.N, model.layer
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, N, model)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    pattern = get_measurement_pattern_from_MBQC_model(s1, s2, model, input_logical_basis="X",
                                                      output_logical_basis="X")
    holes = {tuple(c) for _, c in _MBQC_arangement_of_qubits(s1, s2, N)}
    plane = lambda z: [n for n, p in pos.items() if abs(p[2] - z) < 1e-9
                       and not (p[0] % 1 == 0 and p[1] % 1 == 0 and (int(p[0]), int(p[1])) in holes)]
    ins, outs = plane(0.0), plane(float(s3))
    keep = set(ins) | set(outs)
    # Sliding window: a node gets a Stim qubit when its layer is reached, and
    # is measured and its qubit recycled once all its neighbours exist. The
    # tableau then holds about two layers plus the open planes, instead of
    # the whole cluster (O(n^2) per random measurement).
    meas = {n: th for n, th in pattern if n not in keep}
    sim = stim.TableauSimulator(seed=seed)
    slot, free, n_slots = {}, [], 0
    created = set()
    layers = sorted({p[2] for p in pos.values()})
    by_z = {z: [] for z in layers}
    for n, p in pos.items():
        by_z[p[2]].append(n)
    pending = []
    for z in layers:
        for n in by_z[z]:
            if free:
                q = free.pop()
            else:
                q, n_slots = n_slots, n_slots + 1
            slot[n] = q
            sim.h(q)
            for u in G.neighbors(n):
                if u in created:
                    sim.cz(slot[u], q)
            created.add(n)
        pending += [n for n in by_z[z] if n in meas]
        ready = [n for n in pending if all(u in created for u in G.neighbors(n))]
        ready = ([v for v in ready if G.nodes[v]["kind"] == "dual"]
                 + [v for v in ready if G.nodes[v]["kind"] == "primal"])
        rs = set(ready)
        pending = [n for n in pending if n not in rs]
        for v in ready:
            q, th = slot[v], meas[v]
            if isinstance(th, str):
                if th == "X":
                    sim.h(q)
            else:
                if np.isclose(th, np.pi):
                    sim.z(q)
                elif not np.isclose(th, 0):
                    raise ValueError(f"non-Clifford angle {th}")
                sim.h(q)
            sim.measure(q)
            sim.reset(q)
            free.append(q)
    assert not pending
    n_q = n_slots
    # logical operators on the open planes, written on the Stim slots
    remap = {n: slot[n] for n in keep}
    ops = {}
    n_nodes = max(G.nodes()) + 1
    for tag, plane_nodes in (("i", ins), ("o", outs)):
        for j in range(N):
            P = _logical_output_paulis(model, s1, s2, pos, plane_nodes, n_nodes, qubit_id=j, basis="V")
            for name, Pn in ((f"X{tag}{j}", P["Xbar"]), (f"Z{tag}{j}", P["Zbar"])):
                Q = stim.PauliString(n_q)
                for node in range(n_nodes):
                    if Pn[node]:
                        Q[remap[node]] = Pn[node]
                ops[name] = Q
    res = {}
    for kind in "XZ":
        names = [k for k in ops if k[0] == kind]
        det = []
        for r in range(1, len(names) + 1):
            for combo in itertools.combinations(names, r):
                P = stim.PauliString(n_q)
                for c in combo:
                    P *= ops[c]
                if abs(sim.peek_observable_expectation(P)) == 1:
                    det.append("".join(combo))
        res[kind] = det
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["identity", "legacy", "ft", "compact"])
    ap.add_argument("--d", type=int, nargs="+", default=[6])
    ap.add_argument("--delta", type=float, default=1.5)
    ap.add_argument("--s1-extra", type=int, default=0)
    ap.add_argument("--south-extra", type=int, default=1)
    ap.add_argument("--pad", type=int, nargs=2, default=[0, 0])
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--pre", type=int, default=1)
    ap.add_argument("--post", type=int, default=1)
    a = ap.parse_args()
    cnot_ft.set_pad(*a.pad, a.top)
    for d in a.d:
        if a.kind == "identity":
            m = cnot_ft.control(d, 20, a.s1_extra)
        elif a.kind == "compact":
            import utils.MBQC_model_with_decoding as mbqc
            m = mbqc.MBQC_3D_cluster_state(s1=d + a.s1_extra, s2=d, N=2)
            m.Id(0)
            m.CNOT_compact_legacy(0, 1, rail_gap=1)
            m.Id(0)
        else:
            m = cnot_ft.braid(d, 0.5 if a.kind == "legacy" else a.delta, a.s1_extra,
                              1 if a.kind == "legacy" else a.south_extra, a.pre, a.post,
                              None if a.kind == "legacy" else a.width)
        if a.kind == "ft":
            from clearance import check
            fails = check(m, min(2 * d // 3 - d // 3, 4))[2]
            if fails:
                sys.exit(f"geometry fails the clearance check, not running: {fails}")
        r = choi(m)
        print(f"{a.kind} d={d} s1={m.s1} s2={m.s2} pad={cnot_ft.PAD} layers={m.layer}: X-type deterministic {r['X']}; "
              f"Z-type deterministic {r['Z']}", flush=True)
