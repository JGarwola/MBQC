"""p=0 physical logical-observable verifier (stabilizer-frame, gauge-sound).

Tests a gate geometry at p=0 without going through the
correlation-surface decoder or the footprint oracle. The footprint oracle
is gauge-unsound. Any gauge-invariant functional of the z=0 footprint
depends only on the output target, so it cannot tell a Hadamard from the
identity.

Method
------
Build the exact same cluster-state circuit as `run_error_corrected`
(same graph, same measurement pattern, same rotation conventions), but
leave the OUTPUT-plane qubits unmeasured and `save_stabilizer` at the
end. After all bulk measurements the collapsed branch is a stabilizer
state whose restriction to the output plane is the encoded logical
state (byproducts only flip signs). We then evaluate the expectation of
the logical Pauli strings on the output plane:

    <P> = +1 or -1  <=>  P (up to sign) stabilizes the output state
    <P> = 0         <=>  P does not stabilize it

With the input plane measured in X (logical |+/-> prep):

    identity-like gate  ->  <Xbar_out> = +/-1,  <Zbar_out> = 0
    Hadamard-like gate  ->  <Xbar_out> = 0,     <Zbar_out> = +/-1

The test is representative-independent: the stabilizer group of the
saved state contains the 2D-code stabilizers and the +/-Z of every
measured qubit, so ANY representative of the logical class gives the
same verdict. Signs vary shot-to-shot with the byproducts. Magnitude
does not. This makes it a gauge-sound H-vs-identity test.

Always check both input axes. A measure-and-reprepare channel gives an
output eigenstate that does not depend on the input basis, so an X-input
run alone cannot tell it from a coherent gate. The half-cell extension
scenarios ("halfcell*") are coherent Hadamards. The worldline V->F
scenarios ("h", "hsurg", "hcut", "clean", "mfull") are
measure-and-reprepare channels.

Logical operator convention (matches run_error_corrected's readout):
  V-encoded: Xbar = prod X over `logical_X` support at unshifted (x,y);
             Zbar = prod Z over `logical_Z` support.
  F-encoded: Xbar = prod X over `logical_Z` support shifted (-.5,-.5);
             Zbar = prod Z over `logical_X` support shifted (-.5,-.5).
Bulk X-measured qubits are measured as H+measure and outputs would be
too (pattern basis "X"), so a Pauli X string on the pre-readout state
is exactly what the pipeline's X-basis out_parity XOR reads.

Usage:
    python3 hadamard_logical_verifier.py            # run built-in scenarios
    python3 hadamard_logical_verifier.py id h full  # select scenarios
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

import sys
import types

fake = types.ModuleType("quimb")
fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)

import numpy as np


def _build_verifier_sim(model, s1, s2, input_logical_basis="X", seed=None):
    """Build the pipeline's cluster state + bulk measurements in a stim
    TableauSimulator, leaving the OUTPUT-plane qubits unmeasured.

    Mirrors utils/pauli_frame.build_circuit_3d_with_frame_tracking (same
    graph, same node->qubit indexing, same layer order and rotation
    conventions) so the verifier tests the very state the pipeline runs.
    Returns (sim, G, vertices, outputs, n_q).
    """
    import stim
    from utils.build_3d_circuit import (
        generate_RHG_graph_with_MBQC_circuit,
        get_measurement_pattern_from_MBQC_model,
    )
    from utils.MBQC_model_with_decoding import _MBQC_arangement_of_qubits

    s3 = model.layer
    N = model.N
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, N, model)
    vertices = {n: d["pos"] for n, d in G.nodes(data=True)}

    pattern = get_measurement_pattern_from_MBQC_model(
        s1, s2, model,
        input_logical_basis=input_logical_basis,
        output_logical_basis="X")

    # outputs: mirror run_error_corrected (incl. _output_z override and
    # the defect-column filter).
    _defect_xy = {(c[0], c[1]) for _, c in _MBQC_arangement_of_qubits(s1, s2, N)}

    def _on_defect_column(pos):
        x, y, _ = pos
        return (np.isclose(x % 1, 0) and np.isclose(y % 1, 0)
                and (int(round(x)), int(round(y))) in _defect_xy)

    _output_z = getattr(model, "_output_z", s3)
    _ozs = _output_z if isinstance(_output_z, (list, tuple)) else [_output_z]
    outputs = [n for n, d in G.nodes(data=True)
               if any(np.isclose(d["pos"][2], oz) for oz in _ozs)
               and not _on_defect_column(d["pos"])]
    out_set = set(outputs)

    # Bulk pattern: everything except the output-plane readout qubits.
    bulk_pattern = [(n, th) for (n, th) in pattern if n not in out_set]

    n_q = max(G.nodes()) + 1 if G.nodes() else 0
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n_q))
    for u, v in G.edges():
        sim.cz(u, v)

    measurement_dict = dict(bulk_pattern)
    measured_set = set(measurement_dict.keys())
    for z in sorted(set(vertices[v][2] for v in G.nodes())):
        layer_nodes = [v for v in measured_set if np.isclose(vertices[v][2], z)]
        dual_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "dual"]
        primal_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "primal"]
        for node in dual_nodes + primal_nodes:
            theta = measurement_dict[node]
            if isinstance(theta, str) and theta == "Z":
                pass
            elif isinstance(theta, str) and theta == "X":
                sim.h(node)
            else:
                if np.isclose(theta, 0):
                    pass
                elif np.isclose(theta, np.pi):
                    sim.z(node)
                else:
                    raise ValueError(
                        f"non-Clifford measurement angle {theta} at node "
                        f"{node} — the stabilizer verifier only supports "
                        f"X/Z/0/pi patterns")
                sim.h(node)
            sim.measure(node)
    return sim, G, vertices, outputs, n_q


def _logical_output_paulis(model, s1, s2, vertices, outputs, n_q, qubit_id=0,
                           basis=None):
    """Pauli strings (length n_q, indexed by graph-node id) for the logical
    Xbar / Zbar of `qubit_id` on the output plane, in encoding `basis`:

      "V": Xbar = X-loop at logical_X 2D support, Zbar = Z-chain at
           logical_Z support (unshifted primal positions).
      "F": F-defect tube readout — supports swapped AND shifted by
           (-1/2,-1/2) onto the dual columns.
      "D": dual-PLANE code (paper §4.1.1 half-cell extension): the plane
           at z=s3+1/2 carries the H-conjugated code. The V-tube's hole
           continues as a plaquette hole of the dual-plane code, so the
           logical roles swap AT THE SAME (x,y) support: Xbar_D = X-string
           at logical_Z positions, Zbar_D = Z-loop at logical_X positions
           (both unshifted, matched on the z=s3+1/2 output plane).

    default = the model's final per-qubit encoding."""
    from utils.MBQC_model_with_decoding import (
        build_planar_surface_code, _qubit_id_to_label)

    N = model.N
    _, _, logical_X, logical_Z, _, _, _ = build_planar_surface_code(s1, s2, N)
    if basis is None:
        basis = model.qubit_basis[qubit_id] if hasattr(model, "qubit_basis") else "V"
        if getattr(model, "defect_sublattice", "V") == "F":
            basis = "F"
    qb = basis
    shift = (qb == "F")

    def support_nodes(op_row):
        nodes = []
        for q in np.nonzero(op_row)[0]:
            pos = _qubit_id_to_label(q, s1, s2, return_type="p")
            if shift:
                pos = (pos[0] - 0.5, pos[1] - 0.5)
            for out in outputs:
                if (np.isclose(vertices[out][0], pos[0])
                        and np.isclose(vertices[out][1], pos[1])):
                    nodes.append(out)
                    break
        return nodes

    eff_X = logical_X if qb == "V" else logical_Z
    eff_Z = logical_Z if qb == "V" else logical_X
    x_nodes = support_nodes(eff_X[qubit_id])
    z_nodes = support_nodes(eff_Z[qubit_id])

    def make_pauli(nodes, kind):
        import stim
        p = stim.PauliString(n_q)
        for nd in nodes:
            p[nd] = kind
        return p

    return {
        "Xbar": make_pauli(x_nodes, "X"),
        "Zbar": make_pauli(z_nodes, "Z"),
        "x_nodes": x_nodes,
        "z_nodes": z_nodes,
        "basis": qb,
    }


def verify_model(model, s1, s2, shots=3, qubit_id=0, label="",
                 input_logical_basis="X", verbose=True, bases=("V", "F")):
    """Run the verifier, reading the output plane in each encoding in `bases`.

    Returns {basis: {"evX": [...], "evZ": [...]}, "verdict": str}. The
    verdict names the (basis, operator) pairs found stabilized (|<P>|=1
    on every shot)."""
    sims = []
    G = vertices = outputs = n_q = None
    for rep in range(shots):
        sim, G, vertices, outputs, n_q = _build_verifier_sim(
            model, s1, s2, input_logical_basis=input_logical_basis,
            seed=1000 + rep)
        sims.append(sim)

    all_ops = {}
    for b in bases:
        ops = _logical_output_paulis(model, s1, s2, vertices, outputs, n_q,
                                     qubit_id=qubit_id, basis=b)
        if not ops["x_nodes"] and not ops["z_nodes"]:
            continue  # encoding has no support on this output plane
        all_ops[b] = ops
        if verbose:
            print(f"[{label}] basis {b}: Xbar support "
                  f"{sorted(tuple(round(float(c),2) for c in vertices[n]) for n in ops['x_nodes'])}, "
                  f"Zbar support "
                  f"{sorted(tuple(round(float(c),2) for c in vertices[n]) for n in ops['z_nodes'])}")
    if verbose:
        print(f"[{label}] graph {G.number_of_nodes()} nodes, "
              f"{len(outputs)} outputs, model final basis "
              f"{getattr(model, 'qubit_basis', ['V'])[qubit_id]}")

    out = {}
    stabilized = []
    for b, ops in all_ops.items():
        evX = [float(ss.peek_observable_expectation(ops["Xbar"])) for ss in sims]
        evZ = [float(ss.peek_observable_expectation(ops["Zbar"])) for ss in sims]
        out[b] = {"evX": evX, "evZ": evZ}
        if ops["x_nodes"] and all(np.isclose(abs(v), 1) for v in evX):
            stabilized.append(f"Xbar_{b}")
        if ops["z_nodes"] and all(np.isclose(abs(v), 1) for v in evZ):
            stabilized.append(f"Zbar_{b}")
        if verbose:
            print(f"[{label}] <Xbar_{b}> per shot: {evX}")
            print(f"[{label}] <Zbar_{b}> per shot: {evZ}")

    # Interpretation note: a loop operator around a NON-hole position is a
    # product of enforced 2D stabilizers -> deterministically +/-1 for ANY
    # code state (a trivial charge detector, not a logical readout). The
    # informative dichotomy is per-encoding, between the anticommuting pair
    # (Xbar_b, Zbar_b): at most one of the two can be stabilized, and which
    # one tells identity-like (in->in) from Hadamard-like (in->conjugate)
    # IN THAT ENCODING. Read the verdict for the encoding the state ends in.
    inb = input_logical_basis
    conj = "Z" if inb == "X" else "X"
    per_basis = {}
    for b in all_ops:
        xs = f"Xbar_{b}" in stabilized
        zs = f"Zbar_{b}" in stabilized
        det = "X" if xs and not zs else "Z" if zs and not xs else None
        if det == inb:
            per_basis[b] = f"{inb}->{inb} (identity-like)"
        elif det == conj:
            per_basis[b] = f"{inb}->{conj} (HADAMARD-like)"
        elif det is None and not xs and not zs:
            per_basis[b] = "neither logical stabilized"
        else:
            per_basis[b] = "both?!"
    verdict = "; ".join(f"{b}: {v}" for b, v in per_basis.items()) \
        if per_basis else "NO OPERATOR SUPPORT ON OUTPUT PLANE"
    if verbose:
        print(f"[{label}] => {verdict}")
    out["verdict"] = verdict
    out["per_basis"] = per_basis
    out["stabilized"] = stabilized
    return out


# ── Scenarios ────────────────────────────────────────────────────────────────

def _model_original(seq, s1=6, s2=6, N=1):
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(s1, s2, N)
    for g in seq:
        getattr(m, g)(0)
    return m


def _model_fixed(seq, s1=6, s2=6, N=1, ph="full"):
    from utils.fixed_cnot import FixedCNOTModel
    m = FixedCNOTModel(s1=s1, s2=s2, N=N, physical_hadamard=ph)
    for g in seq:
        (m.Hadamard if g == "Hadamard" else getattr(m, g))(0)
    return m


def _model_clean_vf(K1=4, K2=4, s1=6, s2=6):
    """Straight V-tube (Id x K1) -> flip encoding -> straight F-tube (Id x K2).
    The simplest V->F worldline geometry."""
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(s1, s2, 1)
    for _ in range(K1):
        m.Id(0)
    zT = m.layer
    m.qubit_basis = ["F"]
    m._encoding_transitions = {0: [(zT, "F")]}
    for _ in range(K2):
        m.Id(0)
    return m


def _make_shift_surgery(cut=True, seam=True):
    """twist_fn applying the model's OWN recorded half-lattice-shift surgery:
      cut : remove the primal z-link qubits listed in `discarded_qubits`
            ((x,y,z)-(x,y,z+1) links -> node at (x,y,z+0.5)).
      seam: for each `unusual_connections` entry (x,y,z)->(x-.5,y-.5,z+1),
            CZ-connect the below-slit primal z-link qubit (x,y,z-0.5) to the
            above-slit dual z-link qubit (x-.5,y-.5,z+1): the body-diagonal
            (-1/2,-1/2,+1/2) identification of Tournaire et al. Fig 5."""
    def surgery(G, model):
        pos = {n: tuple(round(float(c), 3) for c in d["pos"])
               for n, d in G.nodes(data=True)}
        p2n = {p: n for n, p in pos.items()}
        if cut:
            for (x, y, z, *_rest) in getattr(model, "discarded_qubits", []):
                n = p2n.get((round(float(x), 3), round(float(y), 3),
                             round(float(z) + 0.5, 3)))
                if n is not None and G.has_node(n):
                    G.remove_node(n)
        if seam:
            for (x, y, z, x2, y2, z2) in getattr(model, "unusual_connections", []):
                a = p2n.get((round(float(x), 3), round(float(y), 3),
                             round(float(z) - 0.5, 3)))
                b = p2n.get((round(float(x2), 3), round(float(y2), 3),
                             round(float(z2), 3)))
                if a is not None and b is not None \
                        and G.has_node(a) and G.has_node(b):
                    G.add_edge(a, b)
    return surgery


def _scenario_halfcell(d=6, height=4, input_logical_basis="X",
                       N=1, s1=None, qubit_id=0):
    """§4.1.1 global Hadamard, done as the paper actually says: extend the
    measurement pattern by HALF A UNIT CELL (no twist, no rewiring). The
    foliated cluster advances the code by an H-conjugation every half
    layer, so terminating on the dual plane at z=s3+1/2 reads the
    H-conjugated code. The V-tube is extended one more defect layer so its
    holes puncture the dual plane (where they act as plaquette holes)."""
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    s1 = s1 if s1 is not None else d
    m = MBQC_3D_cluster_state(s1, d, N)
    for _ in range(height):
        m.Id(0)
    m.Hadamard_global_halfcell()
    return verify_model(
        m, s1, d, bases=("D",),
        input_logical_basis=input_logical_basis, qubit_id=qubit_id,
        label=(f"half-cell extension (global H), {input_logical_basis} "
               f"input, N={N}, qubit {qubit_id}"))


def _scenario_global(d=6, height=6, z_cut=3.0, preserve_seam=True):
    """§4.1.1 global Hadamard: straight V-tube memory; every node strictly
    above z_cut is displaced by the body diagonal (-1/2,-1/2,+1/2) and the
    nearest-neighbour CZ adjacency is recomputed (optionally re-adding the
    pre-shift cross-cut edges). The V-tube's punctures above the cut land on
    the dual sublattice, so the tube continues as an F-tube; the output
    plane moves to the dual plane at height+1/2."""
    from _proto_h import make_twist
    m = _model_original(["Id"] * height, d, d)
    m._twist_fn = make_twist(z_cut, shift=(-0.5, -0.5, 0.5),
                             preserve_seam=preserve_seam)
    m._output_z = m.layer + 0.5
    return verify_model(
        m, d, d,
        label=f"global half-cell twist z_cut={z_cut} seam={preserve_seam}")


def main():
    d = 6
    scenarios = {
        # Calibration: V-memory must read IDENTITY-like.
        "id": lambda: verify_model(
            _model_original(["Id", "Id", "Id"], d, d), d, d,
            label="V-memory Id x3"),
        # Calibration 2: frame-only full-mode H is PHYSICALLY identity.
        "full": lambda: verify_model(
            _model_fixed(["Id", "Hadamard", "Id"], d, d, ph="full"), d, d,
            label="FixedCNOTModel Hadamard_full (frame H)"),
        # Z-input axis for the frame-full FixedCNOT Hadamard: is it a true
        # physical identity (Z->Z) or an Xbar measure-and-reprep (Z->X)?
        # The X->X pipeline validation cannot tell these apart.
        "fullz": lambda: verify_model(
            _model_fixed(["Id", "Hadamard", "Id"], d, d, ph="full"), d, d,
            input_logical_basis="Z",
            label="FixedCNOTModel Hadamard_full, Z input"),
        # Native line-defect V->F Hadamard (bent worldline).
        "h": lambda: verify_model(
            _model_original(["Id", "Hadamard", "Id"], d, d), d, d,
            label="MBQC_3D Id;Hadamard;Id (V->F)"),
        "hz": lambda: verify_model(
            _model_original(["Id", "Hadamard", "Id"], d, d), d, d,
            input_logical_basis="Z",
            label="MBQC_3D Id;Hadamard;Id, Z input"),
        # Native Hadamard WITH the model's recorded half-shift surgery
        # (discarded z-link cut + body-diagonal seam edges) applied to
        # the physical graph via the gated _twist_fn hook.
        "hsurg": lambda: (lambda m: (
            setattr(m, "_twist_fn", _make_shift_surgery(cut=True, seam=True)),
            verify_model(m, d, d, label="Id;Hadamard;Id + cut+seam surgery"))[-1])(
            _model_original(["Id", "Hadamard", "Id"], d, d)),
        "hcut": lambda: (lambda m: (
            setattr(m, "_twist_fn", _make_shift_surgery(cut=True, seam=False)),
            verify_model(m, d, d, label="Id;Hadamard;Id + cut-only surgery"))[-1])(
            _model_original(["Id", "Hadamard", "Id"], d, d)),
        # Clean V->F worldline (simplest V->F geometry).
        "clean": lambda: verify_model(
            _model_clean_vf(3, 3, d, d), d, d,
            label="clean V-tube -> F-tube (no transition surgery)"),
        # Model-level chained V->F->V Hadamard_full (paper §logical_H).
        "mfull": lambda: verify_model(
            _model_original(["Id", "Hadamard_full", "Id"], d, d), d, d,
            label="MBQC_3D Id;Hadamard_full;Id (chained V->F->V)"),
        # Z-basis input axis: coherent H must map Zbar-input -> Xbar-output.
        # (A measure-and-reprep channel gives a Zbar/Xbar output eigenstate
        # INDEPENDENT of the input basis — this run discriminates.)
        "mfullz": lambda: verify_model(
            _model_original(["Id", "Hadamard_full", "Id"], d, d), d, d,
            input_logical_basis="Z",
            label="MBQC_3D Id;Hadamard_full;Id, Z input"),
        "idz": lambda: verify_model(
            _model_original(["Id", "Id", "Id"], d, d), d, d,
            input_logical_basis="Z", label="V-memory Id x3, Z input"),
        # H^2 must be identity.
        "mfull2": lambda: verify_model(
            _model_original(["Id", "Hadamard_full", "Id", "Hadamard_full",
                             "Id"], d, d), d, d,
            label="MBQC_3D Id;Hfull;Id;Hfull;Id (H^2)"),
        "mfull2z": lambda: verify_model(
            _model_original(["Id", "Hadamard_full", "Id", "Hadamard_full",
                             "Id"], d, d), d, d,
            input_logical_basis="Z",
            label="MBQC_3D H^2, Z input"),
        # Paper 4.1.1 global half-cell extension: straight V-tube, whole
        # upper sublattice repositioned by (-1/2,-1/2,+1/2) with the old
        # cross-cut adjacency preserved; read the shifted (dual) plane.
        "global": lambda: _scenario_global(d, preserve_seam=True),
        "globalns": lambda: _scenario_global(d, preserve_seam=False),
        # §4.1.1 half-cell extension, faithful (no twist): read the dual
        # plane. Coherent global H <=> X input -> Zbar_D det AND
        # Z input -> Xbar_D det.
        "halfcell": lambda: _scenario_halfcell(d, input_logical_basis="X"),
        "halfcellz": lambda: _scenario_halfcell(d, input_logical_basis="Z"),
        # N=2: the global H must act as H on EVERY encoded qubit.
        "halfcell2a": lambda: _scenario_halfcell(
            d, input_logical_basis="X", N=2, s1=12, qubit_id=0),
        "halfcell2b": lambda: _scenario_halfcell(
            d, input_logical_basis="X", N=2, s1=12, qubit_id=1),
        "halfcell2az": lambda: _scenario_halfcell(
            d, input_logical_basis="Z", N=2, s1=12, qubit_id=0),
        "halfcell2bz": lambda: _scenario_halfcell(
            d, input_logical_basis="Z", N=2, s1=12, qubit_id=1),
    }
    picks = sys.argv[1:] or list(scenarios)
    for p in picks:
        fn = scenarios.get(p)
        if fn is None:
            print(f"unknown scenario '{p}' (have: {list(scenarios)})")
            continue
        print("=" * 72)
        fn()


if __name__ == "__main__":
    main()
