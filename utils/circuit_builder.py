"""Measurement pattern + Qiskit circuit construction.

`get_measurement_pattern_from_MBQC_model` derives, for every qubit of the RHG
graph, the measurement basis (X bulk, Z defect tubes, input/output logical
bases); `build_circuit_3d_with_frame_tracking` emits the Qiskit circuit with
NO conditional mid-circuit corrections (byproducts are frame-tracked offline,
see utils/pauli_frame.py); `build_circuit_3d_gate_based_byproducts` is the
older conditional-gate variant. `_encoding_at_z` / `ybar_support_bases` are
per-layer encoding and logical-Ybar readout-support helpers.
"""

import networkx as nx
import numpy as np
from typing import Tuple, List, Dict, Set
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.circuit.library import SGate, SdgGate
from .rhg_graph import (
    generate_RHG_graph_with_MBQC_circuit,
)

def ybar_support_bases(s1, s2, N, i, qubit_basis="V"):
    """Per-node measurement bases realising the logical Ȳ_i on a code plane.

    Ȳ = i·X̄·Z̄.  In the planar (two-hole) code X̄ is the star/loop around one
    hole and Z̄ the string between the holes; they anticommute, so their
    supports cross on an odd number of qubits.  On the crossing qubit(s) q*
    the product X̄·Z̄ acts as X·Z = −iY, i.e. Ȳ must be measured in the Y
    basis there.  Away from the crossing Ȳ is plain X (on the star) or plain
    Z (on the string).  This returns a dict {(x,y) 2D pos: 'X'|'Z'|'Y'} that
    a single-shot mixed-basis measurement of the plane must realise to read
    the logical Ȳ observable — you cannot recover Ȳ by XOR-ing a separate
    X-basis run and Z-basis run (they demand conflicting bases at q*).

    For an F-encoded qubit the X/Z roles swap and positions shift to the
    dual sublattice (handled by the caller's ``_pos_for_basis``); here we
    return positions on the primal sublattice and let the caller shift.
    """
    from .MBQC_model_with_decoding import (
        build_planar_surface_code, _qubit_id_to_label)
    _, _, logical_X, logical_Z, _, _, _ = build_planar_surface_code(s1, s2, N)
    # For a V qubit X̄=star(logical_X), Z̄=string(logical_Z); F swaps them.
    xop, zop = (logical_X, logical_Z) if qubit_basis != "F" else (logical_Z, logical_X)
    xs = {tuple(np.round(_qubit_id_to_label(q, s1, s2, return_type="p"), 4))
          for q in np.nonzero(xop[i])[0]}
    zs = {tuple(np.round(_qubit_id_to_label(q, s1, s2, return_type="p"), 4))
          for q in np.nonzero(zop[i])[0]}
    cross = xs & zs
    bases = {}
    for p in xs:
        bases[p] = "X"
    for p in zs:
        bases[p] = "Z"
    for p in cross:
        bases[p] = "Y"      # X·Z = −iY on the anticommuting crossing
    return bases, cross



def _encoding_at_z(model, qubit_id, z):
    """Return the V/F encoding of logical qubit `qubit_id` at z-layer `z`.

    The correlation-surface constraint loop must know each qubit's
    encoding *per z-layer*, not just the single final encoding,
    because a Hadamard flips V<->F partway through the circuit. Gates that
    never change encoding (Id/X/Z/CNOT, all V) return "V" at every z, so
    this is a no-op for them.

    Priority:
      1. ``model._encoding_at(qubit_id, z)`` if present (FixedCNOTModel) —
         authoritative per-layer map from recorded transitions.
      2. Reconstruct from the gate log (MBQC_3D_cluster_state): start "V",
         flip on each Hadamard event whose layer <= z.
      3. Fall back to the single ``qubit_basis[qubit_id]``.
    """
    fn = getattr(model, "_encoding_at", None)
    if callable(fn):
        try:
            return fn(qubit_id, int(round(z)))
        except Exception:
            pass
    gate_log = getattr(model, "gate", None)
    if gate_log is not None:
        basis = "V"
        h_layers = sorted(
            info[1] for (name, info) in gate_log
            if name == "Hadamard" and len(info) >= 2 and info[0] == qubit_id)
        for h_layer in h_layers:
            if z >= h_layer:
                basis = "F" if basis == "V" else "V"
        # Only trust the reconstruction if the qubit actually Hadamards;
        # otherwise defer to qubit_basis (handles non-Hadamard models).
        if h_layers:
            return basis
    qb = getattr(model, "qubit_basis", None)
    if qb is not None and qubit_id < len(qb):
        return qb[qubit_id]
    return "V"



def build_circuit_3d_gate_based_byproducts(
    G: nx.Graph,
    vertices: dict,  # Map: v_id -> (x, y, z)
    outputs: list,
    measurement_pattern: list, # List of (qubit_index, angle)
    single_qubit_gates: list, # list of (v_id, [gates]) where gates are 'X', 'Z'
    inputs: list, # unused; could be used for state initialization
) -> QuantumCircuit:
    """
    Refined MBQC circuit builder
    """

    n = max(G.nodes()) + 1 if G.nodes() else 0
    edges = list(G.edges())
    measurement_dict = dict(measurement_pattern)
    bulk_vertices = list(measurement_dict.keys())
    node_to_mbit = {node: i for i, node in enumerate(bulk_vertices)} # qubit index to m_reg index
    already_measured = set()
    pauli_frame = {} # initialize pauli frame information
    for v in bulk_vertices+outputs:
        pauli_frame[v] = {'X': 0, 'Z': 0}

    # setup a qiskit circuit elements
    m_reg = ClassicalRegister(len(bulk_vertices), 'm')
    c_reg = ClassicalRegister(len(outputs), 'c')
    q_reg = QuantumRegister(num_nodes, 'q')
    qc = QuantumCircuit(q_reg, m_reg, c_reg)


    def byproduct_gate_based(v):

        # Define the Flow Function f(v)
        # For a 3D lattice, the successor is typically the node at (x, y, z+1)
        def get_successor(v):
            # Look for a neighbor at the same (x,y) but higher z
            for neighbor in G.neighbors(v):
                if vertices[neighbor][2] > vertices[v][2]:
                    return neighbor
            return None
        
        # Byproduct Propagation
        m_bit_idx = node_to_mbit[v]
        fv = get_successor(v)
        if fv is not None:
            with qc.if_test((m_reg[m_bit_idx], 1)):
                qc.x(q_reg[fv])

        # Alternative (unused):
            #for neighbor in G.neighbors(fv):
            #        if neighbor != v and neighbor not in already_measured:

            for neighbor in G.neighbors(v):
                if neighbor != fv and neighbor not in already_measured:
                    with qc.if_test((m_reg[m_bit_idx], 1)):
                        qc.z(q_reg[neighbor])
        already_measured.add(v)

    # State Initialization
    qc.h(q_reg)
    for u, v in edges:
        qc.cz(q_reg[u], q_reg[v])

    def measure_and_byproduct(v, theta):
       
        # Apply rotation gates before measurement
        if isinstance(theta, str) and theta == "Z":
            pass
        else:
            if np.isclose(theta, 0):
                pass
            elif np.isclose(theta, np.pi / 2):
                qc.append(SGate(), [q_reg[v]])
            elif np.isclose(theta, np.pi):
                qc.z(q_reg[v])
            elif np.isclose(theta, 3 * np.pi / 2):
                qc.append(SdgGate(), [q_reg[v]])
            else:
                qc.rz(-theta, q_reg[v])
            
            qc.h(q_reg[v])
        qc.measure(q_reg[v], m_reg[node_to_mbit[v]])
        byproduct_gate_based(v)

    # measure all physical qubits in the proper order
    for z in sorted(set(vertices[v][2] for v in G.nodes())):

        dual_nodes = [
            v for v in bulk_vertices
            if np.isclose(vertices[v][2], z) and G.nodes[v]["kind"] == "dual"]

        primal_nodes = [
            v for v in bulk_vertices
            if np.isclose(vertices[v][2], z) and G.nodes[v]["kind"] == "primal"]

        # if z is a half integer, no correction, just measure in X
        if np.isclose(z % 1, 0.5):
            for node in dual_nodes + primal_nodes:
                if node in bulk_vertices:
                    measure_and_byproduct(node, 0.0)

        else:
            syndromes_layer = {} # node index and meas outcome for sydromes, reset for each layer
            pos = {n: d["pos"] for n, d in list(G.nodes(data=True))}
            for node in dual_nodes:
                if node in bulk_vertices:
                    theta = measurement_dict[node]
                    measure_and_byproduct(node, theta)

                    m_bit_idx = node_to_mbit[node]
                    # Record position and classical bit index;
                    # actual outcome must be read from the bitstring after simulation
                    syndromes_layer[node] = [pos[node], m_bit_idx]
    

            # # decoding at each integer z layer
            # from MBQC_model_with_decoding import decode_from_given_parity_check_matrix
            # N = 1 # there is no qubit for now
            # qubit_flip_X, qubit_flip_Z = decode_from_given_parity_check_matrix(s1, s2, N, 
            #                             unchecked_coords=[], 
            #                             mistake_syndromes=mistake_syndromes)[2:4]

            # # coords to index
            # def get_node_from_pos(G, target_pos, tol=1e-6):
            #     for n, data in G.nodes(data=True):
            #         pos = data["pos"]
            #         if np.allclose(pos, target_pos, atol=tol):
            #             return n
            #     return None  # or raise error
            # Z_ids = [get_node_from_pos(G, coords + (z,)) for coords in qubit_flip_Z]
            # X_ids = [get_node_from_pos(G, coords + (z,)) for coords in qubit_flip_X]
            
            # for zid in Z_ids:
            #     qc.z(q_reg[zid])
            # for xid in X_ids:
            #     qc.x(q_reg[xid])

            # measure primal qubits in the same layer
            for node in primal_nodes:
                if node in bulk_vertices:
                    theta = measurement_dict[node]
                    measure_and_byproduct(node, theta)

    # Measure output layer in X basis to a different register
    for i, qidx in enumerate(outputs):
        qc.h(q_reg[qidx])
        #measure_and_byproduct(node, 0.0)
        qc.measure(q_reg[qidx], c_reg[i]) #FIX
    
    return qc

def build_circuit_3d_with_frame_tracking(
    G: nx.Graph,
    vertices: dict,
    outputs: list,
    measurement_pattern: list,
    inputs: list, # can be used later to modify initial state
):
    """
    Build the 3D MBQC circuit **without** mid-circuit by-product corrections.

    The circuit is identical to ``build_circuit_3d_gate_based_byproducts``
    except that the ``if_test`` / conditional X and Z gates are omitted.  Instead, the
    by-product propagation is handled classically via ``PauliFrameTracker``.

    Returns
    -------
    qc : QuantumCircuit
        The Qiskit circuit (H + CZ cluster state + measurements, no corrections).
    metadata : dict
        Keys:
          - ``node_to_mbit``: dict mapping measured node id → m_reg bit index
          - ``measured_vertices``: list of measured node ids (in m_reg order)
          - ``measurement_order``: list of (node_id, theta) in the order measured
          - ``output_to_creg``: dict mapping output node id → c_reg bit index
    """
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    from qiskit.circuit.library import SGate, SdgGate

    n = len(G.nodes())
    edges = list(G.edges())
    measured_vertices = [v for v, _ in measurement_pattern]

    m_reg = ClassicalRegister(len(measured_vertices), 'm')
    c_reg = ClassicalRegister(len(outputs), 'c')
    q_reg = QuantumRegister(n, 'q')
    qc = QuantumCircuit(q_reg, m_reg, c_reg)
    node_to_mbit = {node: i for i, node in enumerate(measured_vertices)} # node index to clasical register bit index

    # ── Cluster state preparation ────────────────────────────────────────────
    qc.h(q_reg)
    for u, v in edges:
        qc.cz(q_reg[u], q_reg[v])

    # ── Measurements in layer order (no by-product corrections) ──────────────
    measurement_dict = dict(measurement_pattern)
    measured_set = set(measurement_dict.keys())
    measurement_order = []

    for z in sorted(set(vertices[v][2] for v in G.nodes())):
        layer_nodes = [
            v for v in measured_set
            if np.isclose(vertices[v][2], z)
        ]
        # Sort by kind: dual first, then primal (same order as the
        # conditional-gate builder)
        dual_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "dual"]
        primal_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "primal"]

        for node in dual_nodes + primal_nodes:
            theta = measurement_dict[node]

            # Rotation before measurement
            if np.isclose(theta, 0):
                pass
            elif np.isclose(theta, np.pi / 2):
                qc.append(SGate(), [q_reg[node]])
            elif np.isclose(theta, np.pi):
                qc.z(q_reg[node])
            elif np.isclose(theta, 3 * np.pi / 2):
                qc.append(SdgGate(), [q_reg[node]])
            else:
                qc.rz(-theta, q_reg[node])

            qc.h(q_reg[node])
            m_bit_idx = node_to_mbit[node]
            qc.measure(q_reg[node], m_reg[m_bit_idx])
            measurement_order.append((node, theta))

    # ── Output measurements ──────────────────────────────────────────────────
    output_to_creg = {}
    for i, qidx in enumerate(outputs):
        qc.h(q_reg[qidx])
        qc.measure(q_reg[qidx], c_reg[i])
        output_to_creg[qidx] = i

    metadata = {
        "node_to_mbit": node_to_mbit,
        "measured_vertices": measured_vertices,
        "measurement_order": measurement_order,
        "output_to_creg": output_to_creg,
    }

    return qc, metadata

# ══════════════════════════════════════════════════════════════════════════════
# Error-corrected execution with Pauli Frame Tracking + PyMatching decoding
# ══════════════════════════════════════════════════════════════════════════════


def get_measurement_pattern_from_MBQC_model(s1:int, s2:int, 
                                            MBQC_model, 
                                            input_logical_basis="X", 
                                            output_logical_basis="X") -> List[Tuple[int, float]]:
    N = MBQC_model.N
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, N, MBQC_model)
    s3 = MBQC_model.layer
    defect_coords_primal = set()
    if hasattr(MBQC_model, "get_defect_tubes_primal"):
        primal_tubes = MBQC_model.get_defect_tubes_primal()
        for key, coords in primal_tubes.items():
            defect_coords_primal.update(coords)
            
    defect_coords_dual = set()
    if hasattr(MBQC_model, "get_defect_tubes_dual"):
        dual_tubes = MBQC_model.get_defect_tubes_dual()
        if dual_tubes:
            for key, coords in dual_tubes.items():
                defect_coords_dual.update(coords)
    
    input_layer_nodes = []
    output_layer_nodes = []
    for i in range(N):
        for n, d in G.nodes(data=True):
            x, y, z = d["pos"]
            if np.isclose(z, 0):
                input_layer_nodes.append(n)
            if np.isclose(z, s3):
                output_layer_nodes.append(n)
    
    

    # The readout plane is not always z=s3. A model may override it via
    # `_output_z` (scalar or list; e.g. the §4.1.1 half-cell Hadamard reads
    # the dual plane at s3+0.5). Assign the output basis at the actual
    # readout plane(s). The default is _output_z = s3.
    _output_z = getattr(MBQC_model, "_output_z", s3)
    _ozs = _output_z if isinstance(_output_z, (list, tuple)) else [_output_z]
    # Regional half-cell (per-qubit Hadamard_halfcell): the readout surface
    # is STEPPED — inside R = [xlo, xhi] it is the dual plane at s3+0.5 and
    # the primal plane at s3 is BULK there; outside R it is the primal
    # plane at s3 (no nodes exist above). No-op when unset.
    _hc_region = getattr(MBQC_model, "_half_cell_region", None)

    def _is_output_pos(pos):
        if not any(np.isclose(pos[2], oz) for oz in _ozs):
            return False
        if _hc_region is not None:
            _xlo, _xhi = _hc_region
            inside = _xlo <= pos[0] <= _xhi
            if np.isclose(pos[2], s3):
                return not inside      # z=s3 inside the mesa is bulk
            return inside              # z=s3+0.5 exists only inside
        return True

    # Per-qubit output basis (list/tuple): needed for mixed registers such
    # as Hadamard_halfcell (H on the mesa qubit, identity on spectators) —
    # the H-image is read in the conjugate basis of the spectators'. Plane
    # rule: the mesa dual plane (z=s3+0.5) carries the halfcell qubits'
    # basis; the base plane (z=s3) carries the regular qubits' basis.
    _halfq_pat = getattr(MBQC_model, "_halfcell_qubits", None) or set()

    def _ob_for_pos(pos):
        if not isinstance(output_logical_basis, (list, tuple)):
            return output_logical_basis
        if _halfq_pat and pos[2] > s3 + 1e-6:
            return output_logical_basis[next(iter(_halfq_pat))]
        if _halfq_pat:
            # halfcell mixed register: the base plane (z=s3) carries the
            # regular (non-mesa) qubits' basis.
            for i in range(N):
                if i not in _halfq_pat:
                    return output_logical_basis[i]
            return output_logical_basis[0]
        # Plain-lattice per-qubit output bases (e.g. an injected qubit
        # read in its own basis while spectators stay in theirs): each
        # output node carries the basis of the NEAREST qubit in x — the
        # region split at the midpoints between adjacent defect columns
        # (the same convention the dislocation/S planes use via their
        # explicit splits).
        _q_xs = {i_: c_[0] for i_, c_ in MBQC_model.qubits_index_coordinates}
        _best = min(range(N), key=lambda i_: abs(pos[0] - _q_xs.get(i_, 0.0)))
        return output_logical_basis[_best]

    # Dislocation Hadamard: the readout surface is the displaced image of
    # the pre-s3 plane (post z = s3-1/2 over the slab, fractional wedge
    # top, s3 outside). Nodes carry their pre-image position; select by it.
    _dl_pat = getattr(MBQC_model, "_dislocation", None)
    # Rebit phase gate S: same hcut lattice as the dislocation-H; outputs are
    # the displaced pre-s3 plane, selected by pre-image z. The S images are
    # MIXED-basis operators (membership-verified), so the plane carries a
    # per-NODE basis map (star/loop→their own type, dressing loops→Z),
    # defaulting to each qubit's region basis west/east of the register
    # midline. Run A (in X): q_a joint Z image + q_j X-string. Run B (in Z):
    # q_j Z-loop + q_a X-star ⊗ Z-dress.
    _sr_pat = getattr(MBQC_model, "_s_rebit", None)
    _sr_node_basis = None
    _sr_split = None
    if _sr_pat is not None:
        _xa, _xj = _sr_pat["x_a"], _sr_pat["x_j"]
        _xh = _xj - 0.5                       # F-hole column (west shift)
        _ylo, _yhi = _sr_pat["ylo"], _sr_pat["yhi"]
        _jid, _aid = _sr_pat["j"], _sr_pat["ir"]

        def _sr_ob(i):
            if isinstance(output_logical_basis, (list, tuple)):
                return output_logical_basis[i]
            return output_logical_basis

        _sr_node_basis = {}

        def _sr_mark(pts, b):
            for p in pts:
                _sr_node_basis[(round(p[0], 4), round(p[1], 4))] = b

        if _sr_pat.get("dual"):
            # DUALIZED rebit S (j primal, I/R dual). All supports are in
            # PRE coords on the displaced pre-s3 plane. The readout is
            # DRESSING-FREE (single Pauli type per operator).
            # closure="arch" (rebit_s_dual_arch_composite.py): the I/R
            # rebit walks back HOME, so the a-side supports live on the
            # home posts (column x_a-1/2) instead of the fresh column.
            if _sr_pat.get("closure") == "arch":
                _fa1 = _xa - 0.5              # HOME F column (pre)
                _srd_chain = [(_fa1, _ylo + 0.5 * k)
                              for k in range(int(2 * (_yhi - _ylo)) - 1)]
            else:
                _fa1 = _xa + 0.5              # fresh F column (pre)
                _srd_chain = [(_fa1, _ylo)]   # Xbar_ff chain qubit (pre)
            _fylo = _ylo - 0.5
            # A: Zbar_ff = ring@LOWER hole (img(Xa) a-side factor)
            _srd_ring_lo = [(_fa1, _ylo - 1), (_fa1, _ylo),
                            (_fa1 - 0.5, _fylo), (_fa1 + 0.5, _fylo)]
            # j rings: B = spectator-side hole (Xbar_j scorer); A = the
            # braided hole (the img(Za) j-factor — ring@A only!)
            _srd_ringB = [(_xj, _yhi - 0.5), (_xj, _yhi + 0.5),
                          (_xj - 0.5, _yhi), (_xj + 0.5, _yhi)]
            _srd_ringA = [(_xj, _ylo - 0.5), (_xj, _ylo + 0.5),
                          (_xj - 0.5, _ylo), (_xj + 0.5, _ylo)]
            if _sr_ob(_aid) == "Z":
                # run A' (input X): q_a reads Zff ring@lo (det {XX}),
                # q_j its Xbar ring@B (det {XX,ZX})
                _sr_mark(_srd_ring_lo, "Z")
                _sr_mark(_srd_ringB, "X")
            else:
                # run B' (input Z): q_a reads the all-X joint image
                # img(Za) = Xbar_j(ring@A) (x) Xbar_ff(chain), det
                # {ZX,ZZ}. Zbar_j is in the YY-class (not a readable
                # product) — q_j carries NO independent score in run B'.
                _sr_mark(_srd_ringA + _srd_chain, "X")
                _sr_mark(_srd_ringB, "X")
            _sr_split = (_xa + _xj) / 2.0
        else:
            _sr_loop_up = [(_xh, _yhi - 1), (_xh, _yhi),
                           (_xh - 0.5, _yhi - 0.5), (_xh + 0.5, _yhi - 0.5)]
            _sr_loop_lo = [(_xh, _ylo - 1), (_xh, _ylo),
                           (_xh - 0.5, _ylo - 0.5), (_xh + 0.5, _ylo - 0.5)]
            _sr_string = [(x, _yhi - 0.5)
                          for x in range(int(_xh + 0.5), _sr_pat["s1"] + 1)]
            _sr_fresh_link = [(_xa + 1, _ylo + 0.5)]
            # run-B mixed Z̄_a image (membership-verified min-weight rep):
            # X-part = q_j's LOWER-hole east string; Z-part = south-boundary
            # chain up the x_a column + fresh link.
            _sr_za_xpart = [(x, _ylo - 0.5)
                            for x in range(int(_xh + 0.5), _sr_pat["s1"] + 1)]
            _sr_za_zpart = ([(x + 0.5, 0) for x in range(1, int(_xa))]
                            + [(_xa, y + 0.5) for y in range(0, int(_yhi))]
                            + [(_xa + 1, _ylo + 0.5)])
            if _sr_ob(_aid) == "Z":
                # run A (input X): q_a reads the joint Z image, q_j its
                # X-string
                _sr_mark(_sr_fresh_link + _sr_loop_lo, "Z")
                _sr_mark(_sr_string, "X")
            else:
                # run B (input Z): q_j reads its Z-loop, q_a the mixed image
                # (X east string at ylo-0.5, Z-dressing chain on the a side)
                _sr_mark(_sr_za_xpart, "X")
                _sr_mark(_sr_za_zpart + _sr_loop_up, "Z")
            _sr_split = (_xa + _xj) / 2.0
    # State injection (paper App. A.1 / Fig. 12; `inject_state`): the
    # punctual qubit q* — the one-qubit gap of the U-shaped defect — is
    # measured in the INJECTION basis instead of the input-plane logical
    # basis; the connector is removed in graph generation (defect); the
    # rest of the z=0 plane is measured in X (vacuum creation — no
    # input-plane logical preparation). Pattern contract per the
    # stim-verified geometry (verification/magic_injection.py).
    _inj_pat = getattr(MBQC_model, "_injections", None)
    _inj_qstar = {}
    if _inj_pat:
        assert input_logical_basis == "X", (
            "inject_state models require input_logical_basis='X' (the "
            "z=0 plane is vacuum creation; the logical state comes from "
            "the q* teleport, not from a boundary preparation)")
        for _spec in _inj_pat.values():
            if _spec.get("punctual") is None:
                continue     # complete-U (fullU) control: no gap qubit
            _b = _spec["basis"]
            if _b == "A":
                raise NotImplementedError(
                    "basis='A' (|A> = T magic state) is non-Clifford and "
                    "cannot run under AerSimulator('stabilizer'). Use "
                    "X/Y/Z injections to calibrate the injection channel "
                    "error rate under noise and feed it into the exact "
                    "15-to-1 distillation channel "
                    "(verification/distill_15to1.py; "
                    "sweeps/sweep_injection_distill.py).")
            _qx, _qy, _qz = _spec["punctual"]
            _inj_qstar[(round(float(_qx), 4), round(float(_qy), 4))] = _b

    # Mixed X-readout dressing for the dislocation target (stim-verified):
    # the X̄_ff readout carries one Z factor on the link between the
    # original partner hole and the fresh upper hole — that node must be
    # Z-measured when the target's output basis is "X".
    _dl_dress_xy = None
    if _dl_pat is not None:
        _dpx, _dpy = _dl_pat["partner_full"]
        _dl_dress_xy = (round(_dpx + 0.5, 4), round(_dpy, 4))

    def _dl_target_basis():
        if isinstance(output_logical_basis, (list, tuple)):
            return output_logical_basis[_dl_pat["target"]]
        return output_logical_basis

    # Logical-Y (mixed-basis) plane support. Ȳ = i·X̄·Z̄ is NOT a uniform
    # plane basis: it needs per-node measurement on the Ȳ operator support
    # (star→X, string→Z, anticommuting crossing→Y); vacuum stays X. A
    # single mixed-basis measurement of the plane reads the logical Ȳ (you
    # cannot XOR a separate X-run and Z-run — they need conflicting bases at
    # the crossing). Supported here for the global-string case (the S-gate
    # readout is a single logical Ȳ). See ybar_support_bases().
    _in_is_Y = isinstance(input_logical_basis, str) and input_logical_basis == "Y"
    _out_is_Y = isinstance(output_logical_basis, str) and output_logical_basis == "Y"
    if _in_is_Y:
        # A logical |Y⟩ = |+i⟩ eigenstate is NOT boundary-preparable: the
        # topological code has only rough (|0⟩) and smooth (|+⟩) boundaries;
        # |Y⟩ is a magic state requiring injection (inject_state basis="Y",
        # the paper's Eq.-32 resource) — a mixed-basis input measurement does
        # NOT project onto a Ȳ eigenstate (verified empirically: no logical-Y
        # signal is deterministic). Y is a valid OUTPUT basis (read S|+⟩ =
        # |Y⟩). As an INPUT use the injection layer,
        # model.inject_state(q, basis="Y") with the vacuum "X" input plane
        # (see verification/_dbg_injection_pipeline.py).
        raise NotImplementedError(
            "input_logical_basis='Y' is not supported: a logical |Y> "
            "eigenstate is not boundary-preparable (it is a magic state). "
            "Use model.inject_state(qubit, basis='Y') with "
            "input_logical_basis='X' — injection is pipeline-integrated. "
            "Y is available as an OUTPUT basis for reading S|+> = |Y>.")
    y_in_bases, y_out_bases = {}, {}
    if _in_is_Y or _out_is_Y:
        for _iq in range(N):
            _qb = (MBQC_model.qubit_basis[_iq]
                   if hasattr(MBQC_model, "qubit_basis") else "V")
            _bmap, _cx = ybar_support_bases(s1, s2, N, _iq, _qb)
            for (_x, _y), _bb in _bmap.items():
                _px, _py = ((_x, _y) if _qb != "F" else (_x - 0.5, _y - 0.5))
                _key = (round(_px, 4), round(_py, 4))
                if _in_is_Y:
                    y_in_bases[_key] = _bb
                if _out_is_Y:
                    y_out_bases[_key] = _bb

    def _on_defect(p):
        return p in defect_coords_primal or p in defect_coords_dual

    _disloc_frame = _dl_pat is not None or _sr_pat is not None

    def pick_basis(node, pos, pre_pos=None):
        # Assign Z measurement if it's on a defect path. The tubes are given
        # in the model's (pre-dislocation) frame. Above a dislocation cut a
        # displaced node can land on a tube coordinate it does not belong to
        # (its pre position differs), so there the pre position decides.
        if _on_defect(pos) and not (
                _disloc_frame and pre_pos is not None
                and tuple(round(c, 6) for c in pre_pos) != tuple(round(c, 6) for c in pos)
                and not _on_defect(tuple(pre_pos))):
            return "Z"
        elif np.isclose(pos[2], 0):
            # Injection: q* is measured in the injection basis (the
            # teleport that carries the injected state onto the logical).
            if _inj_qstar:
                _b = _inj_qstar.get((round(pos[0], 4), round(pos[1], 4)))
                if _b is not None:
                    return _b
            if _in_is_Y:
                return y_in_bases.get((round(pos[0], 4), round(pos[1], 4)), "X")
            return input_logical_basis
        elif _dl_pat is not None:
            if pre_pos is not None and np.isclose(pre_pos[2], s3):
                # Z-measured dressing link of the target's mixed X-readout.
                # Parity-gated: a stacked H·H (n_gates even) is the
                # coherent IDENTITY on the home pair, read with the standard
                # star and no dressing.
                if (_dl_dress_xy is not None and _dl_target_basis() == "X"
                        and _dl_pat.get("n_gates", 1) % 2 == 1
                        and np.isclose(pre_pos[0], _dl_dress_xy[0])
                        and np.isclose(pre_pos[1], _dl_dress_xy[1])):
                    return "Z"
                if isinstance(output_logical_basis, (list, tuple)):
                    # Plane split for mixed registers: the DISPLACED part of
                    # the readout surface (pos z != s3: slab plane at s3-1/2
                    # + wedge fractions) carries the dislocation target's
                    # basis; the flat part (pos z == s3, outside the x-slab)
                    # carries the spectators'.
                    if np.isclose(pos[2], s3):
                        for _i in range(N):
                            if _i != _dl_pat["target"]:
                                return output_logical_basis[_i]
                    return output_logical_basis[_dl_pat["target"]]
                return _ob_for_pos(pos)
            return 0.0
        elif _sr_pat is not None:
            # Rebit-S readout plane = displaced pre-s3 plane. Per-NODE basis
            # from the S image supports (mixed operators), falling back to
            # the region default west/east of the register midline.
            if pre_pos is not None and np.isclose(pre_pos[2], s3):
                key = (round(pre_pos[0], 4), round(pre_pos[1], 4))
                if key in _sr_node_basis:
                    return _sr_node_basis[key]
                if isinstance(output_logical_basis, (list, tuple)):
                    return (output_logical_basis[_sr_pat["ir"]]
                            if pre_pos[0] <= _sr_split
                            else output_logical_basis[_sr_pat["j"]])
                return output_logical_basis
            return 0.0
        elif _is_output_pos(pos):
            if _out_is_Y:
                return y_out_bases.get((round(pos[0], 4), round(pos[1], 4)), "X")
            return _ob_for_pos(pos)
        return 0.0

    measurement_pattern = [
        (n, pick_basis(n, d["pos"], d.get("pre"))) for n, d in G.nodes(data=True)
    ]
    #print(measurement_pattern)
    return measurement_pattern

