"""Decisive stim validation of the logical-Ȳ readout SUPPORT (channel test).

The pipeline honesty controls (X->Y, Z->Y ~50%) are confounded: with an
X-input only the X̄ surface closes, so ~50% could be a correct Ȳ or garbage
from a non-closing Z̄ surface.  And no boundary-preparable input has a
definite Ȳ (|Y> is a magic state), so end-to-end determinism can't be
sampled.

This test sidesteps both problems by validating the Ȳ readout SUPPORT as an
operator, in stim, with the defect structure ACTIVE (the naive
unmeasured-cluster check is wrong — logicals propagate through Z-measured
defect tubes).  Method (identity-channel / Choi):

  Build the SAME cluster + bulk measurements as run_error_corrected, but
  leave BOTH the input plane (z=0) AND output plane (z=s3) logical qubits
  unmeasured.  Measure everything else (bulk X, defect Z).  The residual
  stabilizer state is the identity channel's Choi state; a logical L̄ is
  preserved by the channel iff  L̄_out · L̄_in  is stabilized (|<.>|=1).

  Controls:  X̄_out·X̄_in  and  Z̄_out·Z̄_in  MUST be stabilized (memory works).
  Neg ctrl:  X̄_out·Z̄_in  must NOT be (mismatched logicals anticommute).
  TEST:      Ȳ_out·Ȳ_in  (Ȳ = mixed star→X, string→Z, crossing→Y from
             ybar_support_bases) MUST be stabilized  ⟹ the Ȳ readout support
             is a correct bulk-propagating logical Ȳ.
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
from utils.build_3d_circuit import (
    generate_RHG_graph_with_MBQC_circuit,
    get_measurement_pattern_from_MBQC_model, ybar_support_bases)
from utils.MBQC_model_with_decoding import (
    MBQC_3D_cluster_state, _MBQC_arangement_of_qubits, _qubit_id_to_label)

S1 = S2 = 6
N = 1


def build_channel_sim(model, seed):
    """Cluster + bulk measurements, leaving BOTH z=0 and z=s3 non-defect
    planes unmeasured (identity-channel Choi state)."""
    s3 = model.layer
    G = generate_RHG_graph_with_MBQC_circuit(S1, S2, N, model)
    vertices = {n: d["pos"] for n, d in G.nodes(data=True)}
    pattern = get_measurement_pattern_from_MBQC_model(
        S1, S2, model, input_logical_basis="X", output_logical_basis="X")
    _defect_xy = {(c[0], c[1]) for _, c in _MBQC_arangement_of_qubits(S1, S2, N)}

    def on_defect(pos):
        x, y, _ = pos
        return (np.isclose(x % 1, 0) and np.isclose(y % 1, 0)
                and (int(round(x)), int(round(y))) in _defect_xy)

    outs = [n for n, d in G.nodes(data=True)
            if np.isclose(d["pos"][2], s3) and not on_defect(d["pos"])]
    ins = [n for n, d in G.nodes(data=True)
           if np.isclose(d["pos"][2], 0) and not on_defect(d["pos"])]
    free = set(outs) | set(ins)
    bulk = [(n, th) for (n, th) in pattern if n not in free]

    n_q = max(G.nodes()) + 1
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n_q))
    for u, v in G.edges():
        sim.cz(u, v)
    md = dict(bulk)
    for z in sorted(set(vertices[v][2] for v in G.nodes())):
        layer = [v for v in md if np.isclose(vertices[v][2], z)]
        dual = [v for v in layer if G.nodes[v]["kind"] == "dual"]
        prim = [v for v in layer if G.nodes[v]["kind"] == "primal"]
        for node in dual + prim:
            th = md[node]
            if isinstance(th, str) and th == "Z":
                pass
            elif isinstance(th, str) and th == "X":
                sim.h(node)
            elif isinstance(th, str) and th == "Y":
                sim.s_dag(node); sim.h(node)
            else:
                if np.isclose(th, 0):
                    pass
                elif np.isclose(th, np.pi):
                    sim.z(node)
                sim.h(node)
            sim.measure(node)
    return sim, G, vertices, outs, ins, n_q, s3


def plane_pauli(bases_2d, plane_z, vertices, plane_nodes, n_q):
    """stim.PauliString for {(x,y): 'X'|'Z'|'Y'} on a given z-plane."""
    p = stim.PauliString(n_q)
    idx = {(round(float(vertices[v][0]), 4), round(float(vertices[v][1]), 4)): v
           for v in plane_nodes}
    placed = 0
    for (x, y), b in bases_2d.items():
        v = idx.get((round(x, 4), round(y, 4)))
        if v is None:
            continue
        p[v] = b
        placed += 1
    return p, placed


def logical_ops():
    from utils.MBQC_model_with_decoding import build_planar_surface_code
    _, _, lx, lz, _, _, _ = build_planar_surface_code(S1, S2, N)
    star = {tuple(np.round(_qubit_id_to_label(q, S1, S2, "p"), 4)): "X"
            for q in np.nonzero(lx[0])[0]}
    string = {tuple(np.round(_qubit_id_to_label(q, S1, S2, "p"), 4)): "Z"
              for q in np.nonzero(lz[0])[0]}
    ybar, _ = ybar_support_bases(S1, S2, N, 0, "V")
    return star, string, ybar


def main():
    print("=" * 72)
    print("Ȳ CHANNEL VALIDATION (stim, identity memory, defects active)")
    print("=" * 72)
    star, string, ybar = logical_ops()
    shots = 4
    # Build the product operators once per shot and peek.
    def peek(out_bases, in_bases, label):
        evs = []
        for rep in range(shots):
            m = MBQC_3D_cluster_state(S1, S2, N)
            for _ in range(3):
                m.Id(0)
            sim, G, vert, outs, ins, n_q, s3 = build_channel_sim(m, 2000 + rep)
            p_out, no = plane_pauli(out_bases, s3, vert, outs, n_q)
            p_in, ni = plane_pauli(in_bases, 0, vert, ins, n_q)
            prod = p_out * p_in
            evs.append(float(sim.peek_observable_expectation(prod)))
        stab = all(np.isclose(abs(e), 1) for e in evs)
        print(f"  {label:32s} <{'?'}> per shot = "
              f"{[round(e,2) for e in evs]}  -> "
              f"{'STABILIZED' if stab else 'not stabilized'}")
        return stab

    print("\n-- controls (memory must preserve X̄ and Z̄) --")
    okx = peek(star, star, "X̄_out · X̄_in  (expect STAB)")
    okz = peek(string, string, "Z̄_out · Z̄_in  (expect STAB)")
    print("\n-- negative control (mismatched logicals anticommute) --")
    neg = peek(star, string, "X̄_out · Z̄_in  (expect NOT)")
    print("\n-- THE TEST: Ȳ readout support propagates --")
    oky = peek(ybar, ybar, "Ȳ_out · Ȳ_in  (expect STAB)")

    print("\n" + "=" * 72)
    good = okx and okz and (not neg) and oky
    print("RESULT:",
          "Ȳ readout support is a CORRECT bulk-propagating logical Ȳ"
          if good else "INCONCLUSIVE / FAILED — see rows above")
    print("=" * 72)


if __name__ == "__main__":
    main()
