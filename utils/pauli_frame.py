"""
Pauli Frame Tracking for RHG Lattice MBQC Error Correction
===========================================================

In the RHG (Raussendorf–Harrington–Goyal) lattice, error detection works via
**cube stabilizers**: each cube in the lattice defines a stabilizer whose value
is the product (mod 2) of the 6 face-qubit measurements on its boundary.

Lattice geometry
----------------
- Primal vertices: integer coordinates (x, y, z)
- Dual   vertices: half-integer coordinates (x+0.5, y+0.5, z+0.5)
- Primal qubits:   midpoints of primal links (edges between primal vertices)
- Dual   qubits:   midpoints of dual links   (edges between dual vertices)

Cube stabilizers
----------------
- **Primal cube** (centre at half-integer coords):
    Its 6 boundary faces are dual links → the stabilizer multiplies 6 dual
    qubit measurements → detects X errors.
- **Dual cube** (centre at integer coords):
    Its 6 boundary faces are primal links → the stabilizer multiplies 6 primal
    qubit measurements → detects Z errors.

Pauli Frame
-----------
Instead of physically correcting qubits mid-circuit with conditional gates,
we maintain a classical "frame" of Pauli X and Z flags per qubit:
  1. Each measurement outcome updates the frame (by-product propagation).
  2. After syndrome extraction, the decoder proposes corrections that update
     the frame.
  3. At readout the frame is applied classically (flip output bits).

This module provides:
  - `PauliFrameTracker`: the main class for frame tracking and syndrome
    extraction.
  - `build_circuit_3d_with_frame_tracking`: a circuit builder that omits
    mid-circuit corrections and returns the metadata needed for classical
    frame tracking.
  - `run_with_frame_tracking`: end-to-end helper that runs the circuit,
    extracts syndromes, decodes, and returns corrected output bits.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict

from .cell_complex import generate_cells, boundary_3

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def in_window(p, s1, s2, s3, eps=1e-9):
    x, y, z = p
    return (
        -eps <= x <= s1 + eps and
        -eps <= y <= s2 + eps and
        -eps <= z <= s3 + eps
    )

def _pos_key(pos, decimals=6):
    """Round a position tuple to avoid floating-point mismatches in dicts."""
    return tuple(round(c, decimals) for c in pos)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PauliFrameTracker
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class PauliFrameTracker:
    """
    Classical Pauli frame tracker for the 3D RHG lattice.

    Parameters
    ----------
    G : nx.Graph
        The RHG graph produced by ``generate_RHG_graph(s1, s2, s3)``.
        Nodes must have ``'pos'`` (3-tuple) and ``'kind'`` ('primal'/'dual').
    s1, s2, s3 : int
        Lattice dimensions.

    Attributes
    ----------
    frame_X : dict[int, int]
        X-frame flag per node id (0 or 1). A 1 means an X correction is pending.
    frame_Z : dict[int, int]
        Z-frame flag per node id.
    primal_cubes : dict[tuple, list[int]]
        Mapping primal-cube centre → list of up to 6 node ids (dual qubits)
        whose measurements form the cube stabilizer.
    dual_cubes : dict[tuple, list[int]]
        Mapping dual-cube centre → list of up to 6 node ids (primal qubits).
    """

    def __init__(self, G: nx.Graph, s1: int, s2: int, s3: int):
        self.G = G
        self.s1 = s1
        self.s2 = s2
        self.s3 = s3

        self.n = len(G.nodes())
        self.vertices = {n: d["pos"] for n, d in G.nodes(data=True)}
        self.kinds = {n: d["kind"] for n, d in G.nodes(data=True)}

        # Build position → node-id lookup
        self._pos_to_node: Dict[tuple, int] = {}
        for n, pos in self.vertices.items():
            self._pos_to_node[_pos_key(pos)] = n

        # Pauli frame: 0 = no correction, 1 = correction pending
        self.frame_X: Dict[int, int] = {n: 0 for n in G.nodes()}
        self.frame_Z: Dict[int, int] = {n: 0 for n in G.nodes()}

        # Enumerate cube stabilizers
        self.primal_cubes: Dict[tuple, List[int]] = {}
        self.dual_cubes: Dict[tuple, List[int]] = {}
        self._enumerate_cubes()

    # ── Cube enumeration ─────────────────────────────────────────────────────

    def _enumerate_cubes(self):
        """
        Identify all primal and dual cubes whose faces overlap with qubits in G.

        Primal cubes: centres at (x+0.5, y+0.5, z+0.5) for integer x,y,z.
            Boundary faces are dual links → detects X errors.
        Dual cubes: centres at (x, y, z) for integer x,y,z.
            Boundary faces are primal links → detects Z errors.
        """
        s1, s2, s3 = self.s1, self.s2, self.s3

        # ── Primal cubes ─────────────────────────────────────────────────────
        # The centres are at half-integer positions (i+0.5, j+0.5, k+0.5).
        # boundary_3 returns 6 face-links specified as pairs of cube-centres
        # that share the face.  For a primal cube, the face "qubits" live at
        # the midpoints of dual links.
        for ix in range(s1):
            for iy in range(s2):
                for iz in range(s3):
                    centre = (ix + 0.5, iy + 0.5, iz + 0.5)
                    if not in_window(centre, s1, s2, s3):
                        continue
                    face_nodes = self._faces_to_node_ids(centre, kind_filter="dual")
                    if face_nodes:
                        self.primal_cubes[_pos_key(centre)] = face_nodes

        # ── Dual cubes ───────────────────────────────────────────────────────
        # Centres at integer positions; faces are primal links.
        # NOTE: This range covers strictly interior dual cubes only, so
        # their count is (s1-1)*(s2-1)*(s3-1). The primal-cube range
        # (``range(s1)`` etc.) covers all half-integer centres, including
        # those touching the boundary. Boundary dual cubes would also be
        # valid open detectors at the rough boundary; this tracker leaves
        # them out. The pipeline's own checks (utils/checks.py) include the
        # boundary cubes.
        for ix in range(1, s1):
            for iy in range(1, s2):
                for iz in range(1, s3):
                    centre = (float(ix), float(iy), float(iz))
                    if not in_window(centre, s1, s2, s3):
                        continue
                    face_nodes = self._faces_to_node_ids(centre, kind_filter="primal")
                    if face_nodes:
                        self.dual_cubes[_pos_key(centre)] = face_nodes

    def _faces_to_node_ids(self, cube_centre, kind_filter=None) -> Optional[List[int]]:
        """
        For a given cube centre, find the graph node-ids of the 6 face qubits.
        If a face qubit is missing but should be there (i.e. it's inside the 
        lattice window), this cube is 'broken' by a defect and should be discarded.

        Parameters
        ----------
        cube_centre : 3-tuple of float
        kind_filter : 'primal', 'dual', or None
            If given, only return nodes of this kind.

        Returns
        -------
        list of int : node ids found
        None : if the cube is broken by an interior defect
        """
        cx, cy, cz = cube_centre
        # The 6 face midpoints of a unit cube centred at (cx,cy,cz)
        face_midpoints = [
            (cx - 0.5, cy, cz),
            (cx + 0.5, cy, cz),
            (cx, cy - 0.5, cz),
            (cx, cy + 0.5, cz),
            (cx, cy, cz - 0.5),
            (cx, cy, cz + 0.5),
        ]
        nodes = []
        for mp in face_midpoints:
            key = _pos_key(mp)
            nid = self._pos_to_node.get(key)
            if nid is None:
                # If face is inside window but node is missing, it's a defect hole
                if in_window(mp, self.s1, self.s2, self.s3):
                    return None
                else:
                    # Face is outside the window (boundary cube); skip it
                    continue
            
            if kind_filter is None or self.kinds[nid] == kind_filter:
                nodes.append(nid)
        return nodes

    # ── Syndrome extraction ──────────────────────────────────────────────────

    def extract_syndromes(
        self,
        m_bits: str,
        c_bits: str,
        node_to_mbit: Dict[int, int],
        output_to_creg: Dict[int, int],
    ) -> Tuple[Dict[tuple, int], Dict[tuple, int]]:
        """
        Compute cube stabilizer parities from raw physical measurement outcomes.

        For each cube, XOR the physical measurement outcomes of its face qubits.
        A result of 1 indicates a stabilizer fault (error detected).

        Parameters
        ----------
        m_bits : str
            Measurement bitstring for non-output qubits.
        c_bits : str
            Measurement bitstring for output qubits.
        node_to_mbit : dict[int, int]
            Mapping from graph node id → index in m_bits.
        output_to_creg : dict[int, int]
            Mapping from graph node id → index in c_bits.

        Returns
        -------
        primal_syndromes : dict[tuple, int]
            Primal-cube centre → parity (0 or 1).  Nonzero = X-error detected.
        dual_syndromes : dict[tuple, int]
            Dual-cube centre → parity.  Nonzero = Z-error detected.
        """
        def _get_bit(node_id: int) -> int:
            if node_id in node_to_mbit:
                mbit = node_to_mbit[node_id]
                return int(m_bits[len(m_bits) - 1 - mbit])
            elif node_id in output_to_creg:
                creg_idx = output_to_creg[node_id]
                return int(c_bits[len(c_bits) - 1 - creg_idx])
            else:
                return 0

        primal_syndromes: Dict[tuple, int] = {}
        for centre, face_nodes in self.primal_cubes.items():
            parity = 0
            for nid in face_nodes:
                parity ^= _get_bit(nid)
            primal_syndromes[centre] = parity

        dual_syndromes: Dict[tuple, int] = {}
        for centre, face_nodes in self.dual_cubes.items():
            parity = 0
            for nid in face_nodes:
                parity ^= _get_bit(nid)
            dual_syndromes[centre] = parity

        return primal_syndromes, dual_syndromes

    def get_faulty_cubes(
        self,
        m_bits: str,
        c_bits: str,
        node_to_mbit: Dict[int, int],
        output_to_creg: Dict[int, int],
    ) -> Tuple[List[tuple], List[tuple]]:
        """
        Return only the cube centres where the stabilizer parity is 1 (fault).

        Returns
        -------
        faulty_primal : list of (x, y, z) centres of primal cubes with faults
            (indicates X errors)
        faulty_dual : list of (x, y, z) centres of dual cubes with faults
            (indicates Z errors)
        """
        primal_syn, dual_syn = self.extract_syndromes(m_bits, c_bits, node_to_mbit, output_to_creg)
        faulty_primal = [c for c, p in primal_syn.items() if p == 1]
        faulty_dual = [c for c, p in dual_syn.items() if p == 1]
        return faulty_primal, faulty_dual

    # ── Layer-wise grouping ──────────────────────────────────────────────────

    def syndromes_by_layer(
        self,
        m_bits: str,
        c_bits: str,
        node_to_mbit: Dict[int, int],
        output_to_creg: Dict[int, int],
    ) -> Dict[float, Dict[str, List[tuple]]]:
        """
        Group faulty cube centres by their z-coordinate layer.

        This directly feeds into the layerwise decoder:
        - Primal cube faults (at z = k+0.5) → X error syndromes for layer k+0.5
        - Dual cube faults   (at z = k)     → Z error syndromes for layer k

        Returns
        -------
        layers : dict[float, dict[str, list[tuple]]]
            Mapping z-layer → {"X_faults": [...], "Z_faults": [...]}.
        """
        faulty_primal, faulty_dual = self.get_faulty_cubes(m_bits, c_bits, node_to_mbit, output_to_creg)

        layers: Dict[float, Dict[str, List[tuple]]] = defaultdict(
            lambda: {"X_faults": [], "Z_faults": []})

        for centre in faulty_primal:
            z = centre[2]
            layers[z]["X_faults"].append(centre)

        for centre in faulty_dual:
            z = centre[2]
            layers[z]["Z_faults"].append(centre)

        return dict(layers)

    # ── Frame updates ────────────────────────────────────────────────────────

    def reset_frame(self):
        """Reset all Pauli frame flags to zero."""
        for n in self.G.nodes():
            self.frame_X[n] = 0
            self.frame_Z[n] = 0

    def update_frame_from_measurement(
        self,
        v: int,
        outcome: int,
        successor,
        unmeasured_neighbors: List[int],
        basis: str = "X",
    ):
        """
        Update the Pauli frame based on a single qubit measurement.

        Byproduct propagation depends only on whether the measurement is
        in the XY-plane (X- or Y-basis, ``basis in {"X", "Y"}``) or in
        the Z-basis (``basis == "Z"``):

        XY-plane measurement (``basis == "X"`` or ``"Y"``), if outcome == 1:
            - Apply X on every node in ``successor`` (the gflow image g(v))
              → frame_X[w] ^= 1 for each w in successor.
            - Apply Z on every node in ``unmeasured_neighbors``. The
              caller is expected to pass ``Odd(g(v)) \\ ({v} ∪ measured)``
              — i.e. the qubits w whose neighbourhood meets g(v) an odd
              number of times, excluding v itself and qubits already
              measured. (For a single-successor flow g(v) = {f(v)} this
              reduces to N(f(v)) \\ ({v} ∪ measured).)

        Z-basis measurement (``basis == "Z"``), if outcome == 1:
            - Apply Z on every node in ``successor`` (typically None) AND
              on every node in ``unmeasured_neighbors``. The caller is
              expected to pass N(v) ∩ unmeasured. No X byproduct.

        Parameters
        ----------
        v : int
            The measured qubit node id.
        outcome : int
            The LOGICAL measurement result (0 or 1). The caller is
            responsible for converting the physical outcome to the
            logical outcome before calling — see the table below.
        successor : int, Iterable[int], or None
            The gflow image g(v) — a SET of node ids for general gflow,
            or a single int for single-successor causal flow (kept for
            backward compatibility). Pass None when there is no successor
            (e.g. Z-basis measurements, or an output qubit with no flow
            target).
        unmeasured_neighbors : list of int
            Basis-dependent neighbour set; see basis-specific notes above.
        basis : str
            ``"X"`` (default), ``"Y"``, or ``"Z"``. X and Y produce the
            same byproduct propagation; they only differ in how the
            LOGICAL outcome is decoded from the physical outcome.

        Outcome decoding (PHYSICAL → LOGICAL), applied by the caller:
            X-basis  (theta=0):     logical = physical XOR frame_Z[v]
            Y-basis  (theta=pi/2):  logical = physical XOR frame_X[v]
                                                       XOR frame_Z[v]
            Z-basis:                logical = physical XOR frame_X[v]
        ``run_with_frame_tracking`` is the canonical reference for this.
        """
        if outcome != 1:
            return
        # Normalise ``successor`` to an iterable of node ids.
        if successor is None:
            succ_iter = ()
        elif isinstance(successor, int):
            succ_iter = (successor,)
        else:
            succ_iter = tuple(successor)

        if basis == "Z":
            for s in succ_iter:
                self.frame_Z[s] ^= 1
            for n in unmeasured_neighbors:
                self.frame_Z[n] ^= 1
        elif basis in ("X", "Y"):
            # XY-plane measurements share the byproduct propagation rule.
            for s in succ_iter:
                self.frame_X[s] ^= 1
            for n in unmeasured_neighbors:
                self.frame_Z[n] ^= 1
        else:
            raise ValueError(
                f"update_frame_from_measurement: unknown basis {basis!r}; "
                "expected 'X', 'Y', or 'Z'."
            )

    def update_frame_from_correction(
        self,
        node_id: int,
        correction_type: str,
    ):
        """
        Update the Pauli frame with a decoder-recommended correction.

        Parameters
        ----------
        node_id : int
            The qubit on which the correction should be applied.
        correction_type : 'X' or 'Z'
        """
        if correction_type == "X":
            self.frame_X[node_id] ^= 1
        elif correction_type == "Z":
            self.frame_Z[node_id] ^= 1
        else:
            raise ValueError(f"Unknown correction type: {correction_type}")

    def apply_frame_to_readout(
        self,
        readout_bits: Dict[int, int],
        output_qubits: List[int],
        basis: str = "X",
    ) -> Dict[int, int]:
        """
        Apply the accumulated Pauli frame to the readout bits.

        For a measurement basis B, the bit flips by any frame component
        whose Pauli anticommutes with B:
            X-basis: flip by frame_Z              (Z anticommutes with X)
            Y-basis: flip by frame_X XOR frame_Z  (Y anticommutes with both)
            Z-basis: flip by frame_X              (X anticommutes with Z)

        Parameters
        ----------
        readout_bits : dict[int, int]
            Mapping output qubit node id → measured bit value (0 or 1).
        output_qubits : list of int
            List of output qubit node ids.
        basis : str
            The measurement basis ("X", "Y", or "Z").

        Returns
        -------
        corrected : dict[int, int]
            The corrected readout bits.
        """
        corrected = {}
        for q in output_qubits:
            bit = readout_bits.get(q, 0)
            if basis == "X":
                corrected[q] = bit ^ self.frame_Z.get(q, 0)
            elif basis == "Y":
                corrected[q] = (
                    bit
                    ^ self.frame_X.get(q, 0)
                    ^ self.frame_Z.get(q, 0)
                )
            elif basis == "Z":
                corrected[q] = bit ^ self.frame_X.get(q, 0)
            else:
                raise ValueError(f"Unknown readout basis: {basis}")
        return corrected

    # ── Pretty printing ─────────────────────────────────────────────────────

    def summary(self):
        """Print a summary of the cube stabilizer structure."""
        print(f"RHG Lattice Pauli Frame Tracker")
        print(f"  Lattice size: ({self.s1}, {self.s2}, {self.s3})")
        print(f"  Total qubits: {self.n}")
        print(f"  Primal cubes (detect X errors): {len(self.primal_cubes)}")
        print(f"  Dual   cubes (detect Z errors): {len(self.dual_cubes)}")
        n_primal = sum(1 for n in self.G if self.kinds[n] == "primal")
        n_dual = sum(1 for n in self.G if self.kinds[n] == "dual")
        print(f"  Primal qubits: {n_primal}")
        print(f"  Dual   qubits: {n_dual}")

    def print_syndromes(
        self,
        m_bits: str,
        c_bits: str,
        node_to_mbit: Dict[int, int],
        output_to_creg: Dict[int, int],
    ):
        """Print all faulty cube stabilizers."""
        faulty_primal, faulty_dual = self.get_faulty_cubes(
            m_bits, c_bits, node_to_mbit, output_to_creg
        )

        print(f"\n{'═'*60}")
        print(f"Cube Stabilizer Syndrome Report")
        print(f"{'═'*60}")

        if faulty_primal:
            print(f"\n  X-error faults (primal cubes): {len(faulty_primal)}")
            for c in faulty_primal:
                face_ids = self.primal_cubes[c]
                print(f"    Cube centre {c}  (faces: {face_ids})")
        else:
            print(f"\n  X-error faults: none")

        if faulty_dual:
            print(f"\n  Z-error faults (dual cubes): {len(faulty_dual)}")
            for c in faulty_dual:
                face_ids = self.dual_cubes[c]
                print(f"    Cube centre {c}  (faces: {face_ids})")
        else:
            print(f"\n  Z-error faults: none")

        print(f"\n{'═'*60}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Circuit builder with frame tracking (no mid-circuit corrections)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_circuit_3d_with_frame_tracking(
    G: nx.Graph,
    vertices: dict,
    outputs: list,
    measurement_pattern: list,
    single_qubit_gates: dict = None,
    inputs: list = None,
    input_logical_basis: str = 'X',
):
    """
    Build the 3D MBQC circuit **without** mid-circuit by-product corrections.

    The circuit is identical to
    ``circuit_builder.build_circuit_3d_gate_based_byproducts`` except that
    the ``if_test`` / conditional X and Z gates are omitted.  Instead, the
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

    n = max(G.nodes()) + 1 if G.nodes() else 0
    edges = list(G.edges())
    measured_vertices = [v for v, _ in measurement_pattern]

    m_reg = ClassicalRegister(len(measured_vertices), 'm')
    c_reg = ClassicalRegister(len(outputs), 'c')
    q_reg = QuantumRegister(n, 'q')
    qc = QuantumCircuit(q_reg, m_reg, c_reg)

    node_to_mbit = {node: i for i, node in enumerate(measured_vertices)}

    # ── Cluster state preparation ────────────────────────────────────────────
    # Every cluster qubit, inputs included, is prepared in |+⟩ by H and
    # then entangled via CZ. Leaving an input in |0⟩ would not work,
    # because CZ|0⟩|+⟩ = |0⟩|+⟩ leaves it disentangled from the cluster
    # and the logical state would never propagate. The Z-basis input is
    # implemented by measuring
    # the input qubit in Z; the random outcome is corrected via the
    # Pauli frame tracker. This matches the standard MBQC convention
    # for Z-basis logical input.
    for q_idx in range(n):
        qc.h(q_reg[q_idx])
            
    for u, v in edges:
        qc.cz(q_reg[u], q_reg[v])
        
    # ── Single Qubit Gates (e.g. Logical operation encoding) ─────────────────
    if single_qubit_gates:
        # single_qubit_gates format: {node_id: ['X', 'Z', ...]}
        for node, gates_lst in single_qubit_gates.items():
            for gate in gates_lst:
                if gate == 'X':
                    # Logical X (star) is formed by Physical X. 
                    # Commutes with X-basis bulk, flips Z-basis boundaries.
                    qc.x(q_reg[node])
                elif gate == 'Z':
                    # Logical Z (string) is formed by Physical Z.
                    # Flips X-basis bulk (detected by tracking/MWPM).
                    qc.z(q_reg[node])

    # ── Measurements in layer order (no by-product corrections) ──────────────
    measurement_dict = dict(measurement_pattern)
    measured_set = set(measurement_dict.keys())
    measurement_order = []

    for z in sorted(set(vertices[v][2] for v in G.nodes())):
        layer_nodes = [
            v for v in measured_set
            if np.isclose(vertices[v][2], z)
        ]
        # Sort by kind: dual first, then primal
        dual_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "dual"]
        primal_nodes = [v for v in layer_nodes if G.nodes[v]["kind"] == "primal"]

        for node in dual_nodes + primal_nodes:
            theta = measurement_dict[node]
            # Rotation before measurement
            if isinstance(theta, str) and theta == "Z":
                pass
                # Z basis: measure directly, with no rotation.
                #qc.h(q_reg[node])
            elif isinstance(theta, str) and theta == "Y":
                # Y-basis measurement (logical-Ȳ readout support qubit): measure
                # cos(π/2)X + sin(π/2)Y = Y via the standard rz(-π/2)→H→Z record
                # (same convention as the general θ branch below at θ=π/2).
                qc.rz(-np.pi / 2, q_reg[node])
                qc.h(q_reg[node])
            elif isinstance(theta, str) and theta == "X":
                qc.h(q_reg[node])
            else:
                # Convention: measure in basis cos(theta) X + sin(theta) Y by
                # applying ``rz(-theta) -> H -> measure Z`` for the whole
                # XY-plane. SGate / SdgGate must not be used for
                # theta=pi/2, 3*pi/2: SGate = e^{i*pi/4}*rz(+pi/2) has the
                # opposite sign, so theta=pi/2 would measure -Y instead of
                # +Y, which is incompatible with the gflow byproduct rule
                # downstream.
                if np.isclose(theta, 0):
                    pass
                elif np.isclose(theta, np.pi):
                    qc.z(q_reg[node])
                else:
                    qc.rz(-theta, q_reg[node])
                qc.h(q_reg[node])
            m_bit_idx = node_to_mbit[node]
            qc.measure(q_reg[node], m_reg[m_bit_idx])
            measurement_order.append((node, theta))

    # ── Output measurements ──────────────────────────────────────────────────
    output_to_creg = {}
    
    
    for i, qidx in enumerate(outputs):
        # NOTE: ``output_logical_basis`` is intentionally NOT used to insert
        # an H here. The downstream pipeline in ``run_error_corrected``
        # reconstructs the logical X observable via the correlation surface
        # and applies frame corrections to the raw Z-basis output bit. The
        # rest of the pipeline assumes raw output bits are Z-basis, so an H
        # here would break it. The param is kept for caller compatibility.
        qc.measure(q_reg[qidx], c_reg[i])
        output_to_creg[qidx] = i

    metadata = {
        "node_to_mbit": node_to_mbit,
        "measured_vertices": measured_vertices,
        "measurement_order": measurement_order,
        "output_to_creg": output_to_creg,
    }

    return qc, metadata


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# End-to-end helper
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_with_frame_tracking(
    G: nx.Graph,
    s1: int, s2: int, s3: int,
    vertices: dict,
    outputs: list,
    measurement_pattern: list,
    inputs: list = None,
    input_logical_basis: str = 'X',
    noise_model = None,
    shots: int = 1,
):
    """
    End-to-end: build circuit, run, extract syndromes, track Pauli frame,
    and return corrected output bits.

    Parameters
    ----------
    G : nx.Graph
        RHG graph from ``generate_RHG_graph``.
    s1, s2, s3 : int
        Lattice dimensions.
    vertices : dict
        Node id → position mapping.
    outputs : list
        Node ids of the output layer.
    measurement_pattern : list of (node_id, angle)
    noise_model : qiskit NoiseModel or None
    shots : int
        Number of shots.

    Returns
    -------
    results : list of dict
        One entry per shot with keys:
          - ``raw_output``: dict[node_id, bit] before frame correction
          - ``corrected_output``: dict[node_id, bit] after frame correction
          - ``faulty_primal``: list of primal cube centres with faults
          - ``faulty_dual``: list of dual cube centres with faults
          - ``syndromes_by_layer``: layerwise syndrome grouping
          - ``frame_X``, ``frame_Z``: final Pauli frame state
    """
    from qiskit_aer import AerSimulator

    # Build circuit
    qc, metadata = build_circuit_3d_with_frame_tracking(
        G, vertices, outputs, measurement_pattern, inputs=[],
        input_logical_basis=input_logical_basis)

    node_to_mbit = metadata["node_to_mbit"]
    measurement_order = metadata["measurement_order"]
    output_to_creg = metadata["output_to_creg"]

    # Run
    simulator = AerSimulator()
    run_kwargs = {"shots": shots}
    if noise_model is not None:
        run_kwargs["noise_model"] = noise_model
    result = simulator.run(qc, **run_kwargs).result()
    counts = result.get_counts(qc)

    # Process each shot
    all_results = []

    for bitstring, count in counts.items():
        # Split bitstring: Qiskit format is "c_reg m_reg" separated by space,
        # or concatenated with c_reg on the left if no space
        parts = bitstring.split(" ")
        if len(parts) == 2:
            c_bits, m_bits = parts[0], parts[1]
        else:
            # Single string: c_reg is the leftmost bits
            full = parts[0]
            c_bits = full[:len(outputs)]
            m_bits = full[len(outputs):]

        # Create tracker and process
        tracker = PauliFrameTracker(G, s1, s2, s3)

        # ── By-product propagation via frame ─────────────────────────────
        already_measured = set()

        def get_successor(v):
            x, y, z = vertices[v]
            for neighbor in G.neighbors(v):
                nx_, ny, nz = vertices[neighbor]
                if np.isclose(nx_, x) and np.isclose(ny, y) and nz > z:
                    return neighbor
            return None

        for node, theta in measurement_order:
            # Read measurement outcome
            mbit = node_to_mbit[node]
            outcome_physical = int(m_bits[len(m_bits) - 1 - mbit])

            # Basis dispatch and PHYSICAL → LOGICAL outcome decoding.
            # The logical outcome is what the measurement would have read
            # if the accumulated Pauli frame had been physically applied
            # to the qubit beforehand. Since the frame is only tracked
            # classically, we XOR-correct here:
            #
            #   X-basis  (theta=0):     logical = physical XOR frame_Z[v]
            #     X anticommutes with Z, so a Z-frame flips X-meas outcomes.
            #   Y-basis  (theta=pi/2 or 3*pi/2):
            #                           logical = physical XOR frame_X[v]
            #                                              XOR frame_Z[v]
            #     Y anticommutes with both X and Z, so either frame flips
            #     the Y-meas outcome.
            #   Z-basis  (string "Z"):  logical = physical XOR frame_X[v]
            #     Z anticommutes with X, so an X-frame flips Z-meas outcomes.
            #
            # Byproduct propagation depends only on whether the basis is
            # in the XY-plane (basis in {"X","Y"}: X on f(v), Z on
            # N(f(v))\{v,measured}) or in Z (Z on N(v)∩unmeasured).
            if isinstance(theta, str) and theta == "Z":
                outcome_logical = outcome_physical ^ tracker.frame_X[node]
                meas_basis = "Z"
            elif isinstance(theta, (int, float)) and (
                np.isclose(theta, np.pi / 2)
                or np.isclose(theta, 3 * np.pi / 2)
            ):
                outcome_logical = (
                    outcome_physical
                    ^ tracker.frame_X[node]
                    ^ tracker.frame_Z[node]
                )
                meas_basis = "Y"
            else:
                # X-basis (theta=0 or pi) and any other XY-plane angle
                # falls back to the X-basis flip rule. Non-Pauli XY angles
                # additionally rotate the basis itself; the classical XOR
                # decoding here only handles the Pauli cases exactly.
                outcome_logical = outcome_physical ^ tracker.frame_Z[node]
                meas_basis = "X"

            # By-product propagation. Neighbour set depends on basis:
            #   X / Y basis: X^s on f(v), then push X^s through CZ network
            #                of f(v) → Z^s on N(f(v)) \ ({v} ∪ measured).
            #   Z-basis:     Z^s on N(v) ∩ unmeasured (no successor; the
            #                CZ between v and each neighbour transfers Z^s).
            fv = get_successor(node)
            if meas_basis == "Z":
                successor_arg = None
                unmeasured_neighbors = [
                    nb for nb in G.neighbors(node)
                    if nb not in already_measured
                ]
            else:
                successor_arg = fv
                if fv is not None:
                    unmeasured_neighbors = [
                        nb for nb in G.neighbors(fv)
                        if nb != node and nb not in already_measured
                    ]
                else:
                    unmeasured_neighbors = []

            tracker.update_frame_from_measurement(
                node, outcome_logical, successor_arg, unmeasured_neighbors,
                basis=meas_basis)
            already_measured.add(node)

        # ── Syndrome extraction ──────────────────────────────────────────
        faulty_primal, faulty_dual = tracker.get_faulty_cubes(m_bits=m_bits,
                                                              c_bits=c_bits, 
                                                              node_to_mbit=node_to_mbit,
                                                              output_to_creg=output_to_creg)
        layer_syndromes = tracker.syndromes_by_layer(m_bits=m_bits,
                                                    c_bits=c_bits, 
                                                    node_to_mbit=node_to_mbit,
                                                    output_to_creg=output_to_creg)

        # ── Raw output bits ──────────────────────────────────────────────
        raw_output = {}
        for qidx, creg_idx in output_to_creg.items():
            raw_output[qidx] = int(c_bits[len(c_bits) - 1 - creg_idx])

        # ── Apply frame to readout ───────────────────────────────────────
        # ``apply_frame_to_readout`` takes the *physical* measurement basis.
        # ``build_circuit_3d_with_frame_tracking`` always physically measures
        # outputs in Z-basis (no H insertion — see note in the builder), so
        # pass ``basis="Z"`` here; the X-frame anti-commutes with the Z
        # measurement and flips the bit. (For X-basis *logical* readout the
        # active pipeline ``run_error_corrected`` does its own
        # correlation-surface accounting separate from this helper.)
        corrected_output = tracker.apply_frame_to_readout(
            raw_output, list(output_to_creg.keys()),
            basis="Z")

        for _ in range(count):
            all_results.append({
                "raw_output": dict(raw_output),
                "corrected_output": dict(corrected_output),
                "faulty_primal": faulty_primal,
                "faulty_dual": faulty_dual,
                "syndromes_by_layer": layer_syndromes,
                "frame_X": dict(tracker.frame_X),
                "frame_Z": dict(tracker.frame_Z),
            })

    return all_results
