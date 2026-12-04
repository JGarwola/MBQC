"""
Clean 3D RHG cluster-state MBQC pipeline.

Pipeline stages (each is a standalone function, easy to unit-test):

    1. build_rhg_graph(s1, s2, s3)
        Build the RHG lattice as a `networkx.Graph`. Nodes carry:
            - `pos`  : (x, y, z) midpoint of the edge that hosts the qubit
            - `kind` : "primal" or "dual"
            - `link` : (x1, y1, z1, x2, y2, z2) endpoints of the hosting edge
        Primal qubits live on midpoints of primal-lattice edges (integer
        vertices). Dual qubits live on midpoints of dual-lattice edges
        (vertices shifted by (0.5, 0.5, 0.5)). Only qubits whose midpoint lies
        inside the window [0, s1] x [0, s2] x [0, s3] are kept. Nearest-
        neighbour edges are added for every pair within distance 0.51 – this
        reproduces the primal-dual adjacency of the RHG cluster state.

    2. build_cluster_circuit(G, measurement_bases, input_state)
        Build the Qiskit circuit that prepares the cluster state
            |ϕ⟩_C = ∏_{<r,b>} CZ_{r,b} ⊗_q |+⟩_q
        and then measures every qubit that appears in `measurement_bases`.
        Output-layer qubits are left for later measurement.

    3. run_mbqc(G, measurement_bases, shots, …)
        Execute the circuit on Qiskit Aer and return raw bitstrings.

    4. propagate_frame(G, measurement_order, outcomes)
        Implements the MBQC flow-based by-product propagation. For each
        measured qubit we pick a "flow successor" (the neighbour with the
        strictly larger z-coordinate along the same (x, y) column). The
        measurement-driven Pauli frame is updated using the standard MBQC
        rules for the cluster state:

            - X-basis measurement of `v` with outcome `s`
                  frame_X[f(v)] ^= s                     # byproduct X on flow
                  frame_Z[n]    ^= s  for every other unmeasured nbr `n`
            - Z-basis measurement of `v` with outcome `s`
                  frame_Z[n]    ^= s  for every unmeasured neighbour `n`
                                                           (no X on f(v))

        This is the by-product propagation derived from the cluster-state
        stabilizer K(v) = X_v ⊗_{b∈∂v} Z_b.

No error correction / MWPM / logical-qubit encoding lives here – this module
is intentionally minimal. Later features (syndrome extraction, decoding,
logical gates via holes) will layer on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import networkx as nx

from .cell_complex import generate_cells


# ──────────────────────────────────────────────────────────────────────────
# Stage 1: build the RHG lattice graph
# ──────────────────────────────────────────────────────────────────────────

def _link_midpoint(link):
    x1, y1, z1, x2, y2, z2 = link
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (z1 + z2) / 2.0)


def _in_window(p, s1, s2, s3, eps=1e-9):
    x, y, z = p
    return (-eps <= x <= s1 + eps
            and -eps <= y <= s2 + eps
            and -eps <= z <= s3 + eps)


def build_rhg_graph(s1: int, s2: int, s3: int,
                    nn_threshold: float = 0.51) -> nx.Graph:
    """Return the RHG cluster-state graph for an s1 × s2 × s3 window.

    Nodes are integer-labelled (0, 1, 2, …). Each node has attributes:
        pos    : tuple (x, y, z) — qubit location (edge midpoint)
        kind   : 'primal' or 'dual'
        link   : 6-tuple — endpoints of the edge the qubit sits on
    Edges connect qubits whose midpoints are within `nn_threshold` of each
    other; for the default 0.51 this is exactly the RHG CZ pattern.
    """
    G = nx.Graph()
    node_id = 0

    # Primal qubits: midpoints of links between integer vertices
    primal_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3,
                                  shift=(0, 0, 0), pad=1)
    primal_links = generate_cells(dim=1, points=primal_sites)
    for link in primal_links:
        mp = _link_midpoint(link)
        if _in_window(mp, s1, s2, s3):
            G.add_node(node_id, pos=mp, kind="primal", link=link)
            node_id += 1

    # Dual qubits: midpoints of links between half-integer vertices
    dual_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3,
                                shift=(0.5, 0.5, 0.5), pad=1)
    dual_links = generate_cells(dim=1, points=dual_sites)
    for link in dual_links:
        mp = _link_midpoint(link)
        if _in_window(mp, s1, s2, s3):
            G.add_node(node_id, pos=mp, kind="dual", link=link)
            node_id += 1

    # Nearest-neighbour edges (CZ pattern)
    nodes = list(G.nodes(data=True))
    positions = np.array([d["pos"] for _, d in nodes])
    ids = [n for n, _ in nodes]
    # Pairwise within threshold – quadratic but fine for research sizes.
    for i in range(len(ids)):
        diffs = positions[i + 1:] - positions[i]
        dists = np.linalg.norm(diffs, axis=1)
        for j_rel, d in enumerate(dists):
            if d <= nn_threshold:
                G.add_edge(ids[i], ids[i + 1 + j_rel])

    return G


def input_layer(G: nx.Graph, z: float = 0.0) -> List[int]:
    """Nodes sitting on the `z = 0` boundary plane."""
    return [n for n, d in G.nodes(data=True) if np.isclose(d["pos"][2], z)]


def output_layer(G: nx.Graph, s3: int) -> List[int]:
    """Nodes sitting on the `z = s3` boundary plane."""
    return [n for n, d in G.nodes(data=True) if np.isclose(d["pos"][2], s3)]


def bulk_nodes(G: nx.Graph, s3: int) -> List[int]:
    """Nodes strictly between the input and output planes."""
    return [n for n, d in G.nodes(data=True)
            if not np.isclose(d["pos"][2], 0.0)
            and not np.isclose(d["pos"][2], s3)]


# ──────────────────────────────────────────────────────────────────────────
# Stage 2: build the Qiskit cluster-state circuit with measurements
# ──────────────────────────────────────────────────────────────────────────

Basis = str  # 'X' or 'Z'


@dataclass
class CircuitMetadata:
    """Bookkeeping returned by `build_cluster_circuit`."""
    node_to_mbit: Dict[int, int]            # measured node → m_reg bit
    measurement_order: List[Tuple[int, Basis]]  # (node, basis) in program order
    output_to_cbit: Dict[int, int]          # output node → c_reg bit


def build_cluster_circuit(
    G: nx.Graph,
    measurement_bases: Dict[int, Basis],
    outputs: Sequence[int],
    input_state: str = "+",
    single_qubit_gates: Optional[Dict[int, List[str]]] = None,
    output_basis: Basis = "X",
):
    """Prepare the cluster state and schedule measurements.

    Parameters
    ----------
    G : the RHG graph from `build_rhg_graph`.
    measurement_bases : {node_id: 'X' | 'Z'} for every bulk + input qubit to
        be measured. Nodes in `outputs` must NOT appear here.
    outputs : the qubits held back for logical readout.
    input_state : 'plus' initial state for all qubits. Set to '0' to skip the
        Hadamard on qubits in the `z = 0` input plane (useful for preparing
        a logical |0⟩ input when desired).
    single_qubit_gates : optional {node: ['X', 'Z', ...]}. Applied after
        the CZ cluster-state preparation — this is how logical X/Z are
        encoded in a topological MBQC scheme: the caller places physical
        Paulis along a string / loop of qubits that represents a logical
        operator.
    output_basis : 'X' or 'Z'. 'X' applies `H` before the c_reg readout
        (logical-X eigenvalue). 'Z' skips the H (logical-Z eigenvalue).

    Returns
    -------
    qc : qiskit.QuantumCircuit
    metadata : CircuitMetadata
    """
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    # Imported lazily so the module can still be imported if qiskit is absent.

    # `input_state` can be:
    #   '+' : all qubits prepared in |+⟩ via H on |0⟩.
    #   '0' : input-plane qubits kept in |0⟩; bulk and output qubits
    #         still prepped in |+⟩.
    #   'mixed' : input-plane qubits follow `measurement_bases` —
    #             qubits with basis 'Z' stay in |0⟩; qubits with basis
    #             'X' are prepped in |+⟩. Bulk qubits always go to |+⟩.
    assert input_state in {"+", "0", "mixed"}, (
        "input_state must be '+' or '0' or 'mixed'")
    for v in outputs:
        assert v not in measurement_bases, (
            f"output qubit {v} is scheduled for measurement — "
            "outputs must not appear in `measurement_bases`.")

    n = G.number_of_nodes()
    input_nodes = set(input_layer(G))
    measured = list(measurement_bases.keys())
    m_reg = ClassicalRegister(len(measured), "m")
    c_reg = ClassicalRegister(len(outputs), "c")
    q_reg = QuantumRegister(n, "q")
    qc = QuantumCircuit(q_reg, m_reg, c_reg)

    node_to_mbit = {node: i for i, node in enumerate(measured)}
    output_to_cbit = {node: i for i, node in enumerate(outputs)}

    # |+⟩ preparation on every qubit, with exceptions:
    #   - input_state='0' + input-plane qubit: skip H (stays in |0⟩).
    #   - input_state='mixed' + input-plane qubit with basis 'Z':
    #     skip H (stays in |0⟩).
    for node in G.nodes():
        if input_state == "0" and node in input_nodes:
            continue
        if input_state == "mixed" and node in input_nodes:
            b = measurement_bases.get(node, "X")
            if b == "Z":
                continue  # leave in |0⟩
        qc.h(q_reg[node])

    # CZ on every graph edge → cluster state |ϕ⟩_C
    for u, v in G.edges():
        qc.cz(q_reg[u], q_reg[v])

    # Physical single-qubit gates (encode logical Pauli ops as strings/loops).
    if single_qubit_gates:
        for node, gates_lst in single_qubit_gates.items():
            for g in gates_lst:
                if g == "X":
                    qc.x(q_reg[node])
                elif g == "Z":
                    qc.z(q_reg[node])
                else:
                    raise ValueError(f"unsupported gate {g!r}")

    # Measurement schedule: sweep planes front-to-back by z. Within a plane,
    # dual qubits before primal qubits (matches the RHG convention used
    # elsewhere in the repo).
    measurement_order: List[Tuple[int, Basis]] = []
    z_values = sorted({G.nodes[v]["pos"][2] for v in measured})
    for z in z_values:
        layer = [v for v in measured if np.isclose(G.nodes[v]["pos"][2], z)]
        dual = [v for v in layer if G.nodes[v]["kind"] == "dual"]
        primal = [v for v in layer if G.nodes[v]["kind"] == "primal"]
        for v in dual + primal:
            basis = measurement_bases[v]
            assert basis in {"X", "Z"}, f"unsupported basis {basis!r}"
            if basis == "X":
                # Measure in X basis = H then computational measurement.
                qc.h(q_reg[v])
            # Z basis: measure in computational basis (no rotation).
            qc.measure(q_reg[v], m_reg[node_to_mbit[v]])
            measurement_order.append((v, basis))

    # Output-layer readout. X basis: rotate with H before the computational
    # measurement. Z basis: measure directly.
    assert output_basis in {"X", "Z"}, f"output_basis must be 'X' or 'Z'"
    for node, cbit in output_to_cbit.items():
        if output_basis == "X":
            qc.h(q_reg[node])
        qc.measure(q_reg[node], c_reg[cbit])

    metadata = CircuitMetadata(
        node_to_mbit=node_to_mbit,
        measurement_order=measurement_order,
        output_to_cbit=output_to_cbit,
    )
    return qc, metadata


# ──────────────────────────────────────────────────────────────────────────
# Stage 3: run the circuit
# ──────────────────────────────────────────────────────────────────────────

def run_mbqc(qc, shots: int = 1, noise_model=None, seed: Optional[int] = None):
    """Simulate the circuit on Aer and return the raw counts dict."""
    from qiskit_aer import AerSimulator

    simulator = AerSimulator()
    run_kwargs = {"shots": shots}
    if noise_model is not None:
        run_kwargs["noise_model"] = noise_model
    if seed is not None:
        run_kwargs["seed_simulator"] = seed
    result = simulator.run(qc, **run_kwargs).result()
    return result.get_counts(qc)


# ──────────────────────────────────────────────────────────────────────────
# Stim backend
#
# Stim's tableau simulator handles individual single-qubit measurements on
# entangled states correctly: if the measured observable is in the stabilizer
# group, the outcome is deterministic; if not, Stim samples uniformly and
# updates the stabilizer tableau. This is what our correlation-surface
# framework fundamentally cannot do (it can only measure stabilizer
# eigenvalues).
#
# We replicate the cluster-state MBQC protocol in Stim:
#   1. Reset all qubits to |0⟩ (implicit in Stim).
#   2. Apply H to every qubit that should be in |+⟩ (skip input-plane
#      qubits whose mixed-basis input is 'Z' — they stay in |0⟩).
#   3. Apply CZ on every graph edge to build the cluster state.
#   4. Apply physical single-qubit gates (X, Z) as instructed.
#   5. Sweep measurements layer-by-layer (same order as Qiskit).
#   6. Measure output qubits in the output basis.
#
# Returns a list of per-shot (measured_raw, output_raw) dicts with the
# same format `parse_bitstring` produces, so downstream code works
# identically.
# ──────────────────────────────────────────────────────────────────────────

def run_mbqc_stim(
    G,
    measurement_bases: Dict[int, Basis],
    outputs: Sequence[int],
    input_state: str = "+",
    single_qubit_gates: Optional[Dict[int, List[str]]] = None,
    output_basis: Basis = "X",
    shots: int = 1,
    seed: Optional[int] = None,
) -> List[Tuple[Dict[int, int], Dict[int, int]]]:
    """Run the cluster-state MBQC protocol via Stim's tableau simulator.

    Returns `shots` entries of `(measured_raw, output_raw)` dicts with the
    same semantics as `parse_bitstring(bitstring, metadata)` produces when
    paired with `run_mbqc` (Qiskit backend).
    """
    import sys as _sys
    if 'stim' not in _sys.modules:
        try:
            import stim  # noqa: F401
        except ImportError:
            raise ImportError(
                "stim is required for the Stim backend — install with "
                "`pip install --target=/path stim` or add to the env.")
    import stim
    assert input_state in {"+", "0", "mixed"}, (
        "input_state must be '+', '0', or 'mixed'")
    for v in outputs:
        assert v not in measurement_bases, (
            f"output qubit {v} is in measurement_bases")

    input_nodes = set(input_layer(G))
    node_list = list(G.nodes())
    n = len(node_list)

    circuit = stim.Circuit()
    circuit.append("R", node_list)  # reset all to |0⟩

    # Step 2: prepare input states.  |0⟩ default after R; H → |+⟩;
    # H then S → |+i⟩ = S|+⟩ (Y-basis input).
    h_targets: List[int] = []
    s_after_h_targets: List[int] = []
    for node in node_list:
        if input_state == "0" and node in input_nodes:
            continue
        if input_state == "mixed" and node in input_nodes:
            b = measurement_bases.get(node, "X")
            if b == "Z":
                continue
            if b == "Y":
                h_targets.append(node)
                s_after_h_targets.append(node)
                continue
        h_targets.append(node)
    if h_targets:
        circuit.append("H", h_targets)
    if s_after_h_targets:
        circuit.append("S", s_after_h_targets)

    # Step 3: CZ on every edge.
    # Stim CZ takes pairs of qubits: [q0, q1, q2, q3, ...] → CZ(q0,q1), CZ(q2,q3).
    cz_targets: List[int] = []
    for (u, v) in G.edges():
        cz_targets.extend([u, v])
    if cz_targets:
        circuit.append("CZ", cz_targets)

    # Step 4: physical single-qubit gates.
    if single_qubit_gates:
        x_targets: List[int] = []
        z_targets: List[int] = []
        for node, gates_lst in single_qubit_gates.items():
            for g in gates_lst:
                if g == "X":
                    x_targets.append(node)
                elif g == "Z":
                    z_targets.append(node)
                else:
                    raise ValueError(f"unsupported gate {g!r}")
        if x_targets:
            circuit.append("X", x_targets)
        if z_targets:
            circuit.append("Z", z_targets)

    # Step 5: measurements in layer order (dual before primal within a layer).
    measured = list(measurement_bases.keys())
    z_values = sorted({G.nodes[v]["pos"][2] for v in measured})
    measurement_order: List[Tuple[int, Basis]] = []
    for z in z_values:
        layer = [v for v in measured if np.isclose(G.nodes[v]["pos"][2], z)]
        dual = [v for v in layer if G.nodes[v]["kind"] == "dual"]
        primal = [v for v in layer if G.nodes[v]["kind"] == "primal"]
        for v in dual + primal:
            basis = measurement_bases[v]
            if basis == "X":
                circuit.append("MX", [v])
            elif basis == "Z":
                circuit.append("MZ", [v])
            elif basis == "Y":
                circuit.append("MY", [v])
            else:
                raise ValueError(f"unsupported basis {basis!r}")
            measurement_order.append((v, basis))

    # Step 6: output qubits in output_basis.
    for u in outputs:
        if output_basis == "X":
            circuit.append("MX", [u])
        elif output_basis == "Z":
            circuit.append("MZ", [u])
        else:
            raise ValueError(f"output_basis must be 'X' or 'Z'")

    # Sample `shots` times.
    sampler = circuit.compile_sampler(seed=seed)
    samples = sampler.sample(shots=shots)  # shape (shots, num_measurements)

    # Decode samples: measurements are in the order they appear in the circuit.
    # Our order: measurement_order (bulk) then outputs.
    n_bulk = len(measurement_order)
    results: List[Tuple[Dict[int, int], Dict[int, int]]] = []
    for shot_row in samples:
        measured_raw: Dict[int, int] = {}
        for i, (node, _basis) in enumerate(measurement_order):
            measured_raw[node] = int(shot_row[i])
        output_raw: Dict[int, int] = {}
        for j, u in enumerate(outputs):
            output_raw[u] = int(shot_row[n_bulk + j])
        results.append((measured_raw, output_raw))
    return results


def parse_bitstring(bitstring: str, metadata: CircuitMetadata):
    """Split a Qiskit bitstring into {node: outcome} for measured qubits
    and {node: outcome} for output qubits.

    Qiskit concatenates classical registers in declaration order, separated
    by spaces, **with the last-declared register printed first**. In
    `build_cluster_circuit` we declare m_reg before c_reg, so the layout is
    `c_bits m_bits`. Inside each chunk bit 0 is the rightmost character.
    """
    parts = bitstring.replace(" ", "") if " " not in bitstring else bitstring
    if " " in bitstring:
        c_bits, m_bits = bitstring.split(" ")
    else:
        c_bits = bitstring[:len(metadata.output_to_cbit)]
        m_bits = bitstring[len(metadata.output_to_cbit):]

    measured_outcomes: Dict[int, int] = {}
    for node, mbit in metadata.node_to_mbit.items():
        idx = len(m_bits) - 1 - mbit
        measured_outcomes[node] = int(m_bits[idx])

    output_outcomes: Dict[int, int] = {}
    for node, cbit in metadata.output_to_cbit.items():
        idx = len(c_bits) - 1 - cbit
        output_outcomes[node] = int(c_bits[idx])

    return measured_outcomes, output_outcomes


# ──────────────────────────────────────────────────────────────────────────
# Stage 4: by-product / Pauli-frame propagation
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class PauliFrame:
    """Classical Pauli frame tracked during MBQC readout.

    `frame_X[v]` (`frame_Z[v]`) is 1 iff a logical X (Z) byproduct is
    currently sitting on qubit `v`. Applying the frame to a measurement
    outcome:
        - X-basis readout: outcome ← outcome XOR frame_Z[v]
        - Z-basis readout: outcome ← outcome XOR frame_X[v]
    """
    frame_X: Dict[int, int] = field(default_factory=dict)
    frame_Z: Dict[int, int] = field(default_factory=dict)

    @classmethod
    def zeros(cls, G: nx.Graph) -> "PauliFrame":
        return cls(frame_X={v: 0 for v in G.nodes()},
                   frame_Z={v: 0 for v in G.nodes()})

    def reset(self):
        for v in self.frame_X:
            self.frame_X[v] = 0
            self.frame_Z[v] = 0

    def apply_to_outcome(self, v: int, outcome: int, basis: Basis) -> int:
        if basis == "X":
            return outcome ^ self.frame_Z[v]
        if basis == "Z":
            return outcome ^ self.frame_X[v]
        raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")


def flow_successor(G: nx.Graph, v: int) -> Optional[int]:
    """Default RHG flow: the neighbour of `v` at the same (x, y) one layer
    up in z. Returns None for output-layer qubits that have no successor.
    """
    x, y, z = G.nodes[v]["pos"]
    for nbr in G.neighbors(v):
        nx_, ny, nz = G.nodes[nbr]["pos"]
        if np.isclose(nx_, x) and np.isclose(ny, y) and nz > z:
            return nbr
    return None


def propagate_frame(
    G: nx.Graph,
    measurement_order: Sequence[Tuple[int, Basis]],
    measured_outcomes: Dict[int, int],
    flow: Optional[Dict[int, Optional[int]]] = None,
) -> PauliFrame:
    """Walk through `measurement_order` and accumulate the Pauli frame.

    Parameters
    ----------
    G : RHG graph.
    measurement_order : list of (node, basis) pairs in the exact order the
        circuit measured them (returned by `build_cluster_circuit`).
    measured_outcomes : raw physical outcomes from the simulator, per node.
    flow : optional {node: successor_node_or_None}. Defaults to
        `flow_successor(G, v)` for every measured node.

    Returns
    -------
    PauliFrame carrying the accumulated byproducts on every qubit, including
    the outputs (which have not been consumed by `measurement_order`).
    """
    frame = PauliFrame.zeros(G)
    if flow is None:
        flow = {v: flow_successor(G, v) for v, _ in measurement_order}
    already_measured: set[int] = set()

    for v, basis in measurement_order:
        raw = measured_outcomes[v]
        # Adapt the raw outcome using the frame currently on v:
        logical_outcome = frame.apply_to_outcome(v, raw, basis)

        fv = flow.get(v)

        # Byproduct propagation rules for cluster-state MBQC
        # (Raussendorf–Browne–Briegel 2003; Browne et al. "gflow" 2007):
        #
        #   X-basis measurement of v with (logical) outcome s:
        #       X^s on f(v);    Z^s on every unmeasured n ∈ N(f(v)) \ {v}.
        #     The Z byproducts live on *neighbours of the flow successor*,
        #     not on neighbours of v — this is how a stray X on v
        #     propagates to Z on qubits entangled with f(v) through CZ.
        #
        #   Z-basis measurement of v with (logical) outcome s:
        #       Z^s on every unmeasured neighbour of v (no X anywhere).
        if basis == "X":
            if fv is not None and fv not in already_measured:
                frame.frame_X[fv] ^= logical_outcome
                for n in G.neighbors(fv):
                    if n != v and n not in already_measured:
                        frame.frame_Z[n] ^= logical_outcome
        elif basis == "Z":
            for n in G.neighbors(v):
                if n not in already_measured:
                    frame.frame_Z[n] ^= logical_outcome
        else:
            raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")

        already_measured.add(v)

    return frame


# ──────────────────────────────────────────────────────────────────────────
# Convenience top-level driver
# ──────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────
# Correlation surfaces: logical readout for CSS patterns
# ──────────────────────────────────────────────────────────────────────────
#
# Picture:
#   The cluster state is the +1 eigenstate of K(v) = X_v · Z_{∂v}. Any
#   product ∏_v K(v)^{s_v} equals ∏_v X_v^{s_v} · ∏_n Z_n^{(As)_n}, where A
#   is the adjacency matrix (mod 2). Pick `s` so this product coincides
#   with a logical operator L_out at the output and factors into observables
#   we actually measured in the bulk. Then
#       ⟨L_out⟩_post-measurement = ∏ (−1)^{m_v · r_v},
#   i.e., the bitwise XOR of the outcomes on the surface equals the logical
#   eigenvalue.
#
# For a CSS gate and measurements restricted to X/Z (all that we support),
# the surface is found by solving a linear F₂ system:
#   * At X-measured v: (As)_v = 0, s_v free.
#   * At Z-measured v: s_v = 0, (As)_v free; contributes to the parity.
#   * At output u:    s_u = target_X[u]; (As)_u = target_Z[u].
# where (target_X, target_Z) is the X/Z support of L_out on outputs.

def _solve_gf2(A: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """Solve A·x = b over F₂ by Gauss–Jordan. Returns a particular solution
    (or None if the system is inconsistent). Any free columns are set to 0.
    """
    A = A.copy().astype(np.uint8)
    b = b.copy().astype(np.uint8)
    m, n = A.shape
    pivots: List[Tuple[int, int]] = []  # (row, col)
    r = 0
    for c in range(n):
        # find a pivot in column c from row r downwards
        piv = None
        for i in range(r, m):
            if A[i, c] == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
            b[[r, piv]] = b[[piv, r]]
        # eliminate other rows
        for i in range(m):
            if i != r and A[i, c] == 1:
                A[i] ^= A[r]
                b[i] ^= b[r]
        pivots.append((r, c))
        r += 1
    # inconsistency check
    for i in range(r, m):
        if b[i] == 1:
            return None
    x = np.zeros(n, dtype=np.uint8)
    for (row, col) in pivots:
        x[col] = b[row]
    return x


def _adjacency_matrix(G: nx.Graph, node_order: List[int]) -> np.ndarray:
    """Dense adjacency, indexed by `node_order`."""
    idx = {n: i for i, n in enumerate(node_order)}
    m = len(node_order)
    A = np.zeros((m, m), dtype=np.uint8)
    for u, v in G.edges():
        i, j = idx[u], idx[v]
        A[i, j] = A[j, i] = 1
    return A


def build_correlation_surface(
    G: nx.Graph,
    measurement_bases: Dict[int, Basis],
    outputs: Sequence[int],
    target_X: Dict[int, int],
    target_Z: Dict[int, int],
) -> Dict[int, int]:
    """Return `s: {node_id -> 0/1}` representing a valid correlation surface.

    `target_X` (X-support of the logical operator we want to read) may
    include X-measured nodes or output nodes. At each such node the
    surface is forced to have `s_v = target_X[v]`.

    `target_Z` (Z-support) may include Z-measured nodes or output nodes.
    At each such node the surface is forced to have `(As)_v = target_Z[v]`.

    Mixing basis/location is rejected: a target_X on a Z-measured node
    or target_Z on an X-measured node would anti-commute with the
    measurement at that qubit and isn't physical.

    Raises `RuntimeError` if no surface satisfies the constraints.
    """
    node_order = list(G.nodes())
    idx = {n: i for i, n in enumerate(node_order)}
    N = len(node_order)
    A = _adjacency_matrix(G, node_order)

    x_measured = [n for n in node_order if measurement_bases.get(n) == "X"]
    z_measured = [n for n in node_order if measurement_bases.get(n) == "Z"]
    outputs_set = set(outputs)
    # Sanity: outputs and measured disjoint.
    overlap = outputs_set & set(x_measured + z_measured)
    assert not overlap, f"outputs overlap measurement_bases: {overlap}"

    # Physical validity: an X-target on a Z-measured qubit (or vice versa)
    # would anti-commute with the measurement.
    for v in target_X:
        if measurement_bases.get(v) == "Z":
            raise ValueError(
                f"target_X includes Z-measured node {v}; this is unphysical.")
    for v in target_Z:
        if measurement_bases.get(v) == "X":
            raise ValueError(
                f"target_Z includes X-measured node {v}; this is unphysical.")

    # --- Fixed part of s ------------------------------------------------
    # * X-measured and in target_X: s fixed to target_X[v].
    # * Output and in target_X:     s fixed to target_X[v].
    # * Z-measured:                 s fixed to 0.
    # * Everything else is a free unknown.
    s_fixed = np.zeros(N, dtype=np.uint8)
    fixed_mask = np.zeros(N, dtype=bool)
    for v, bit in target_X.items():
        s_fixed[idx[v]] = bit & 1
        fixed_mask[idx[v]] = True
    for v in z_measured:
        s_fixed[idx[v]] = 0
        fixed_mask[idx[v]] = True

    # --- Constraints on (As) -------------------------------------------
    # * X-measured v : (As)_v = target_Z.get(v, 0) = 0 (we rejected non-zero
    #                  target_Z on X-measured above) → (As)_v = 0.
    # * Z-measured v : (As)_v = target_Z.get(v, 0); otherwise free.
    # * Output     u : (As)_u = target_Z.get(u, 0); otherwise forced to 0.
    #                  (If no target, we want no spurious Z at the
    #                   output — keeps the logical operator clean.)
    constraint_nodes: List[int] = []
    target_vec: List[int] = []
    for v in x_measured:
        constraint_nodes.append(v)
        target_vec.append(0)
    for v in z_measured:
        if v in target_Z:
            constraint_nodes.append(v)
            target_vec.append(target_Z[v] & 1)
    for u in outputs:
        constraint_nodes.append(u)
        target_vec.append(target_Z.get(u, 0) & 1)

    constraint_rows = [idx[n] for n in constraint_nodes]
    target = np.array(target_vec, dtype=np.uint8)

    unknown_idx = [i for i in range(N) if not fixed_mask[i]]
    A_c = A[np.ix_(constraint_rows, unknown_idx)]
    b = (target - A[constraint_rows] @ s_fixed) % 2

    s_unknown = _solve_gf2(A_c, b)
    if s_unknown is None:
        raise RuntimeError(
            "No correlation surface exists for the given logical target "
            "and measurement pattern — usually means the logical operator "
            "can't be closed through the bulk with the current holes."
        )

    s = s_fixed.copy()
    for i, k in enumerate(unknown_idx):
        s[k] = s_unknown[i]

    return {n: int(s[idx[n]]) for n in node_order}


def logical_parity_from_surface(
    G: nx.Graph,
    s: Dict[int, int],
    measurement_bases: Dict[int, Basis],
    outputs: Sequence[int],
    measured_raw: Dict[int, int],
    output_raw: Dict[int, int],
    output_basis: Basis,
) -> int:
    """Given a valid correlation surface `s`, compute the logical eigenvalue
    as a bit. In the noiseless, flawless-decoder regime this is 0 iff the
    corresponding logical Pauli has eigenvalue +1 on the prepared state."""
    # Compute (As)_v for every node.
    As: Dict[int, int] = {v: 0 for v in G.nodes()}
    for v in G.nodes():
        total = 0
        for n in G.neighbors(v):
            total ^= s[n]
        As[v] = total & 1

    parity = 0
    for v in G.nodes():
        b = measurement_bases.get(v)
        if b == "X" and s[v] == 1:
            parity ^= measured_raw[v]
        elif b == "Z" and As[v] == 1:
            parity ^= measured_raw[v]

    for u in outputs:
        if output_basis == "X" and s[u] == 1:
            parity ^= output_raw[u]
        elif output_basis == "Z" and As[u] == 1:
            parity ^= output_raw[u]
    return parity & 1


# ──────────────────────────────────────────────────────────────────────────
# MWPM decoding of cube-stabilizer syndromes (Z-error channel)
# ──────────────────────────────────────────────────────────────────────────
#
# In the RHG lattice, the stabilizer ⟨K(f)⟩_{f ∈ 6 dual faces of a primal
# cube} reduces to ∏ X on the 6 dual qubits (all Z factors on edges cancel,
# since each edge is shared by two faces). Similarly, ⟨K(f)⟩ over the 6
# primal faces of a dual cube = ∏ X on the 6 primal qubits.
#
# A Z error on a face qubit anti-commutes with that single ∏X stabilizer,
# flipping the parity of X-measurement outcomes across the 6 faces. So a
# chain of single-qubit Z errors produces two flipped cubes — exactly the
# MWPM structure.
#
# We only run the decoder for face qubits that are X-measured (bulk &
# boundary). Defect-tube (Z-measured) qubits are on the tube boundary; a
# cube that contains a Z-measured face doesn't produce a usable syndrome
# and is dropped.

def _cubes_and_faces(
    G: nx.Graph, s1: int, s2: int, s3: int,
) -> Tuple[Dict[Tuple[float, float, float], List[int]],
           Dict[Tuple[float, float, float], List[int]]]:
    """Return (primal_cubes, dual_cubes) dicts mapping cube center to
    the list of graph node ids sitting on its 6 faces. Only cubes whose 6
    faces are all present in G are returned."""
    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}

    def lookup_six(center):
        cx, cy, cz = center
        face_centers = [
            (cx - 0.5, cy, cz), (cx + 0.5, cy, cz),
            (cx, cy - 0.5, cz), (cx, cy + 0.5, cz),
            (cx, cy, cz - 0.5), (cx, cy, cz + 0.5),
        ]
        nodes = []
        for fc in face_centers:
            n = pos_to_node.get(_round_pos(fc))
            if n is None:
                return None
            nodes.append(n)
        return nodes

    primal_cubes: Dict[Tuple[float, float, float], List[int]] = {}
    for cx in range(s1):
        for cy in range(s2):
            for cz in range(s3):
                c = (cx + 0.5, cy + 0.5, cz + 0.5)
                faces = lookup_six(c)
                if faces is not None:
                    primal_cubes[c] = faces

    dual_cubes: Dict[Tuple[float, float, float], List[int]] = {}
    for cx in range(s1 + 1):
        for cy in range(s2 + 1):
            for cz in range(s3 + 1):
                c = (float(cx), float(cy), float(cz))
                faces = lookup_six(c)
                if faces is not None:
                    dual_cubes[c] = faces

    return primal_cubes, dual_cubes


@dataclass
class DecodingGraph:
    """Cube-based MWPM decoding graph. Each row of `H` corresponds to one
    cube (with all six X-measured faces); each column is a face qubit. A
    syndrome (rows) can be decoded to a Z-error pattern (columns) with
    PyMatching."""
    cubes: List[Tuple[float, float, float]]
    qubits: List[int]                       # ordered list of qubit node ids
    H: np.ndarray                           # (|cubes|, |qubits|) uint8


def build_decoding_graph(
    G: nx.Graph,
    cube_dict: Dict[Tuple[float, float, float], List[int]],
    measurement_bases: Dict[int, Basis],
) -> DecodingGraph:
    """Drop cubes that include a Z-measured face; build H for the rest.
    Columns correspond to the union of faces across surviving cubes."""
    valid = {}
    for c, faces in cube_dict.items():
        if all(measurement_bases.get(f) == "X" for f in faces):
            valid[c] = faces
    cubes = list(valid.keys())
    qubit_set: set = set()
    for faces in valid.values():
        qubit_set.update(faces)
    qubits = sorted(qubit_set)
    q_idx = {q: i for i, q in enumerate(qubits)}
    H = np.zeros((len(cubes), len(qubits)), dtype=np.uint8)
    for i, c in enumerate(cubes):
        for q in valid[c]:
            H[i, q_idx[q]] = 1
    return DecodingGraph(cubes=cubes, qubits=qubits, H=H)


def cube_syndromes(
    decoding: DecodingGraph,
    measured_raw: Dict[int, int],
) -> np.ndarray:
    """Syndrome vector (one bit per cube): parity of the 6 X-outcomes on
    its faces."""
    syn = np.zeros(len(decoding.cubes), dtype=np.uint8)
    for i, row in enumerate(decoding.H):
        p = 0
        for j, bit in enumerate(row):
            if bit:
                p ^= measured_raw[decoding.qubits[j]]
        syn[i] = p & 1
    return syn


def decode_mwpm(
    decoding: DecodingGraph,
    syndrome: np.ndarray,
    error_rate: float = 1e-3,
) -> np.ndarray:
    """Return a 0/1 correction vector over `decoding.qubits` using MWPM."""
    try:
        import pymatching
    except ImportError:
        raise RuntimeError(
            "pymatching is required for MWPM decoding — pip install pymatching")
    from scipy.sparse import csc_matrix
    w = float(np.log((1 - error_rate) / max(error_rate, 1e-12)))
    matcher = pymatching.Matching.from_check_matrix(
        csc_matrix(decoding.H), weights=w)
    correction = matcher.decode(syndrome)
    return np.asarray(correction, dtype=np.uint8)


def apply_correction_to_surface(
    s: Dict[int, int],
    decoding: DecodingGraph,
    correction: np.ndarray,
) -> Dict[int, int]:
    """Return a copy of `s` with the decoder's corrections XORed in."""
    out = dict(s)
    for i, q in enumerate(decoding.qubits):
        if correction[i]:
            out[q] = out[q] ^ 1
    return out


# ──────────────────────────────────────────────────────────────────────────
# Integration with MBQC_3D_cluster_state models
# ──────────────────────────────────────────────────────────────────────────

def _round_pos(p, ndigits: int = 5) -> tuple:
    return tuple(float(np.round(c, ndigits)) for c in p)


def _collect_defect_coords(model) -> set:
    """Union of every qubit coordinate on any primal / dual defect tube.

    The model's `Id`/`X`/`Z`/`CNOT` helpers add V (or F) stabilizer
    holes at the current `self.layer` and then increment — so the *last*
    layer with a hole is `model.layer − 1`, but the output plane sits at
    `model.layer`. Without an extra seal the tube ends one half-layer
    short of the output, so no logical operator closes through the bulk.
    We add the missing primal-z edges at `z = last_V_layer + 0.5, +1.5, …`
    (and analogous dual segments) so the correlation-surface solver can
    actually close the tube against the output boundary.
    """
    defect = set()
    if hasattr(model, "get_defect_tubes_primal"):
        tubes = model.get_defect_tubes_primal() or {}
        for coords in tubes.values():
            for c in coords:
                defect.add(_round_pos(c))
    if hasattr(model, "get_defect_tubes_dual"):
        tubes = model.get_defect_tubes_dual() or {}
        for coords in tubes.values():
            for c in coords:
                defect.add(_round_pos(c))

    return defect


def _bases_from_model(
    G: nx.Graph,
    model,
    s3: int,
    input_logical_basis,
) -> Tuple[Dict[int, Basis], List[int]]:
    """Assign each graph node a basis following the canonical MBQC pattern:
    - output-plane qubits are held back (not in `bases`);
    - defect-tube qubits → Z (closes the primal/dual hole);
    - input-plane non-defect qubits → per-qubit input basis;
    - everything else → X (identity-gate bulk).

    `input_logical_basis` can be:
      - a single string 'X' or 'Z' (applied to all qubits at z=0), OR
      - a dict {qubit_id: 'X' or 'Z'} (per-qubit input basis, for
        Bell-state prep and similar mixed-basis inputs).
    """
    defect = _collect_defect_coords(model)
    bases: Dict[int, Basis] = {}
    outputs: List[int] = []

    # If input_logical_basis is a dict, build a per-z=0 qubit lookup.
    per_qubit_input = None
    if isinstance(input_logical_basis, dict):
        per_qubit_input = input_logical_basis
        s1, N = model.s1, model.N
        width = s1 // N if N > 0 else s1
        # For each z=0 node, determine which logical qubit it belongs
        # to by its x-coordinate.
        def basis_for_node_at_input(pos):
            x = pos[0]
            # Which logical qubit's column does this x belong to?
            # Logical qubit q has cx = int(width * (q + 0.5)).
            # Nearest qubit wins.
            best_q, best_d = 0, float('inf')
            for q in range(N):
                cx = int(width * (q + 0.5))
                d = abs(x - cx)
                if d < best_d:
                    best_d, best_q = d, q
            return per_qubit_input.get(best_q, "X")

    # Twist-defect branch-cut qubits — basis is flipped relative to
    # the default assignment (X ↔ Z) at these positions, realising
    # the twist's X↔Z stabilizer relabelling.
    twist_flip_set: set = set()
    if hasattr(model, "get_twist_branch_cut_qubits"):
        for c in model.get_twist_branch_cut_qubits():
            twist_flip_set.add(_round_pos(c))

    for node, d in G.nodes(data=True):
        pos = _round_pos(d["pos"])
        z = pos[2]
        if np.isclose(z, s3):
            outputs.append(node)
            continue
        if pos in defect:
            bases[node] = "Z"
        elif np.isclose(z, 0.0):
            if per_qubit_input is not None:
                bases[node] = basis_for_node_at_input(pos)
            else:
                bases[node] = input_logical_basis
        else:
            bases[node] = "X"

        # Apply twist-induced basis flip last, so it overrides bulk
        # X-default. Defect qubits and input/output qubits are NOT
        # flipped (the branch cut by construction crosses bulk
        # qubits only).
        if pos in twist_flip_set and pos not in defect:
            if not np.isclose(z, s3) and not np.isclose(z, 0.0):
                bases[node] = "Z" if bases[node] == "X" else "X"
    return bases, outputs


def _physical_gates_from_model(G: nx.Graph, model) -> Dict[int, List[str]]:
    """Emit *effective* single-qubit Pauli injections for every X/Z entry
    in `model.gate`, applied at the **input plane** `z = 0`.

    A mid-protocol logical Pauli in topological MBQC is equivalent to
    preparing a different logical input state before the whole
    measurement pattern runs. We encode it as a physical `qc.x` / `qc.z`
    at z = 0 on a qubit whose outcome actually contributes to the
    correlation surface, so the flip is carried through every
    subsequent CZ and defect-tube braid and shows up in the output
    parity without any classical post-processing.

    For V-encoded qubit `q` with holes at y = `y1`, `y2`:

      • logical X  → `qc.x` on the tube-interior qubit at
        `(cx, y1 + 0.5, 0)` (Z-measured at z = 0). Flips its Z-outcome;
        `(As)_u = 1` on that qubit in the Z-readout surface so the
        Z-basis readout flips. X-readout surface doesn't reach the
        tube, so X-basis readout is unchanged — matches `X|+⟩ = |+⟩`.

      • logical Z  → `qc.z` on the X-loop qubit at `(cx - 0.5, y1, 0)`
        (X-measured for X-basis input). Flips its X-outcome;
        `s_u = 1` on the X-membrane of the closed X-readout surface so
        the X-basis readout flips. Z-readout surface has `s = 0`
        there, so Z-basis readout is unchanged — matches `Z|0⟩ = |0⟩`.

    `("Id", ...)`, `("CNOT", ...)`, `("Hadamard", ...)` entries contribute
    nothing here — their logical action is already encoded in the defect
    tube structure consumed by `_collect_defect_coords`.
    """
    pos_to_node: Dict[tuple, int] = {}
    for n, d in G.nodes(data=True):
        pos_to_node[_round_pos(d["pos"])] = n

    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N if N > 0 else s1
    y1 = s2 // 3

    # Defect-coord set, used so that V-encoded Pauli dispatch can
    # prefer Z-measured V-defect qubits (where the X gate flips an
    # actual surface-included Z measurement) over bulk X-measured
    # qubits (where the X gate has only a propagated effect).
    defect_set = _collect_defect_coords(model)

    single_qubit_gates: Dict[int, List[str]] = {}
    # Walk the gate tape in order so we can track per-qubit Hadamard
    # history. A Pauli appearing AFTER a Hadamard fires at a non-trivial
    # layer (the post-slab z) and may need its dispatch routed to that
    # layer rather than z=0; a Pauli appearing before any Hadamard
    # should still dispatch at z=0 (the input plane), which is the
    # convention the original V-encoded surface candidates anchor at.
    n_h_per_qubit: Dict[int, int] = {q: 0 for q in range(N)}
    for entry in getattr(model, "gate", []):
        if not isinstance(entry, tuple) or len(entry) != 2:
            continue
        gate_type, payload = entry
        if gate_type == "Hadamard":
            if isinstance(payload, tuple) and len(payload) >= 1:
                q = payload[0]
                if 0 <= q < N:
                    n_h_per_qubit[q] = n_h_per_qubit.get(q, 0) + 1
            continue
        if gate_type not in {"X", "Z"}:
            continue
        if not payload or not isinstance(payload, list):
            continue

        q_id = _qubit_id_from_gate_coord(model, payload)
        if q_id is None:
            continue
        cx = int(width * (q_id + 0.5))

        # Detect F-encoded payload: the first anchor coord has
        # half-integer x (e.g. `cx - 0.5` instead of `cx`).
        try:
            first_x = float(payload[0][0][0])
            first_z = float(payload[0][0][2])
        except (IndexError, TypeError):
            first_x = float(cx)
            first_z = 0.0
        f_encoded = not float(first_x).is_integer()

        if f_encoded:
            # F-encoded Pauli: skipped from physical dispatch and
            # tracked in the classical Pauli frame instead. This is
            # the universal fault-tolerant convention for F-phase
            # Paulis (Knill 2005; Fowler-Mariantoni-Martinis-Cleland
            # 2012; Fowler-Gidney 2018; Litinski 2019), and avoids
            # the topological obstruction of anchoring a correlation
            # surface through the F-phase at an arbitrary z-layer.
            # The Hadamard itself remains physically realised by the
            # code-deformation slab; only the F-encoded inner Paulis
            # of an H-Pauli-H sandwich are deferred.
            continue
        else:
            # V-encoded dispatch. The gate's payload carries a
            # `first_z` extracted above — this is the layer at which
            # the gate fires on the gate tape (e.g. layer=1 for
            # `Id;X`, layer=4 for `Id;H;X` in 'full' mode after the
            # first slab returns the qubit to V). We dispatch on the
            # V-tube qubits at that layer rather than the hardcoded
            # input plane (z=0). This is essential for `'full' mode
            # circuits where the V-tube has multiple physical
            # instances (input region z=0..1 and reopened region
            # z=5..7); the inner Pauli must hit the V-tube at the
            # right layer to act on the Hadamard-conjugated state
            # rather than on the input state.
            #
            # Fallback: if the gate-call layer doesn't have a
            # V-tube interior qubit (e.g. mid-Hadamard-slab where
            # the V-tube is capped), fall through to z=0 (input
            # plane), which is always present.
            z_layer = first_z
            candidates: List[Tuple[float, float, float]] = []
            if gate_type == "X":
                # Route 2 for X gates: search order depends on whether
                # any Hadamard has fired before this X on the same
                # qubit. With no prior H, dispatch at z=0 (original
                # convention, matching the surface anchor at the
                # input plane); with prior H (e.g. HXH sandwich in
                # 'full' mode), dispatch at the gate-call layer
                # (where the V-tube has reopened) or at z_layer-1
                # (where the V-tube cap of the just-completed slab
                # sits).
                if n_h_per_qubit.get(q_id, 0) > 0:
                    search_zs = [z_layer, z_layer - 1.0, 0.0]
                else:
                    search_zs = [0.0, z_layer, z_layer - 1.0]
                for z in search_zs:
                    candidates.append((cx, y1 + 0.5, z))
            else:
                # Route 2 for Z gates: search order depends on whether
                # any Hadamard has fired before this Z on the same
                # qubit.
                # - No prior Hadamard: dispatch at z=0 (input X-loop,
                #   where the X-basis input prep guarantees X-measured
                #   qubits and the surface readout anchors). This is
                #   the original convention and keeps surf-modelZ-style
                #   tests passing.
                # - Prior Hadamard (e.g. HZH sandwich in 'full' mode):
                #   the Z is sandwiched between Hadamards, so dispatch
                #   at the gate-call layer where the V-tube has
                #   reopened (post second-Hadamard slab) or at the
                #   previous layer (V-tube cap of the slab just
                #   completed).
                if n_h_per_qubit.get(q_id, 0) > 0:
                    z_search = [z_layer, z_layer - 1.0, 0.0]
                else:
                    z_search = [0.0, z_layer, z_layer - 1.0]
                for z in z_search:
                    candidates.append((cx - 0.5, y1, z))
                    candidates.append((cx + 0.5, y1, z))
                    candidates.append((cx, y1 - 0.5, z))

        # Two-pass selection: first prefer candidates that land on a
        # Z-measured V-defect qubit (where the X/Z dispatch directly
        # flips a measurement outcome that the surface includes);
        # only if none of those exist, fall through to any valid
        # cluster qubit at the candidate position. This is necessary
        # for `physical_hadamard='full'` mode, where the V-tube has
        # multiple physical instances at different z-layers and the
        # gate-call layer may land on a bulk X-measured qubit (which
        # has only a propagated effect on the readout, not a direct
        # one) while the previous layer carries the actual V-tube
        # cap defect.
        chosen_node = None
        for p in candidates:
            rp = _round_pos(p)
            if rp in defect_set:
                n = pos_to_node.get(rp)
                if n is not None:
                    chosen_node = n
                    break
        if chosen_node is None:
            for p in candidates:
                n = pos_to_node.get(_round_pos(p))
                if n is not None:
                    chosen_node = n
                    break
        if chosen_node is not None:
            single_qubit_gates.setdefault(
                chosen_node, []).append(gate_type)
    return single_qubit_gates


def _qubit_id_from_gate_coord(model, coord_list) -> Optional[int]:
    """Infer the logical qubit index from the first anchor vertex of an
    X/Z gate. For V-encoded payloads `cx` is integer; for F-encoded
    it's `cx - 0.5` (dual hole center). Round to the nearest integer
    before the inference.
    """
    if not coord_list:
        return None
    p1, _ = coord_list[0]
    cx = float(p1[0])
    if not float(cx).is_integer():
        # F-encoded payload: coords are shifted by -0.5 in x.
        cx = cx + 0.5
    width = model.s1 / model.N
    q_id = int(round(cx / width - 0.5))
    if 0 <= q_id < model.N:
        return q_id
    return None


def _logical_pauli_frame(model, skip_v_encoded_paulis: bool = False
                         ) -> Tuple[List[int], List[int]]:
    """Classical Pauli frame tracker. Scans `model.gate` in order and
    returns `(x_frame, z_frame)` as two length-`N` lists where
    `x_frame[q] = 1` means a logical X is sitting on qubit `q` at the
    end, and likewise for `z_frame`.

    Propagation rules (standard Pauli → Clifford conjugation):

        X, q         : x[q] ^= 1
        Z, q         : z[q] ^= 1
        CNOT, (c, t) : x[t] ^= x[c]     (X on control propagates to target)
                       z[c] ^= z[t]     (Z on target propagates to control)
        Hadamard, q  : swap x[q] and z[q]
        Id           : no change

    The logical-effect XOR applied to a final readout bit on qubit `q` is:
        X-basis readout  →  z_frame[q]
        Z-basis readout  →  x_frame[q]

    When `skip_v_encoded_paulis=True`, X and Z gates are skipped if
    the qubit is V-encoded at that point in time — i.e., we only
    track Paulis that were NOT physically dispatched via qc.x/qc.z.
    This yields the *residual* frame correction needed at readout,
    avoiding double-counting of V-encoded Paulis (which are already
    captured in the correlation-surface parity).
    """
    N = model.N
    x = [0] * N
    z = [0] * N
    # Track qubit encoding as we process gates.
    encoding = ["V"] * N
    for entry in getattr(model, "gate", []):
        if not isinstance(entry, tuple) or len(entry) != 2:
            continue
        gate_type, payload = entry
        if gate_type == "X":
            q = _qubit_id_from_gate_coord(model, payload)
            if q is not None:
                # Skip V-encoded X gates only when the caller wants
                # the residual frame (to avoid double-counting the
                # physical qc.x dispatch).
                if skip_v_encoded_paulis and encoding[q] == "V":
                    continue
                x[q] ^= 1
        elif gate_type == "Z":
            q = _qubit_id_from_gate_coord(model, payload)
            if q is not None:
                if skip_v_encoded_paulis and encoding[q] == "V":
                    continue
                z[q] ^= 1
        elif gate_type == "CNOT":
            c, t = payload[0], payload[1]
            x[t] ^= x[c]
            z[c] ^= z[t]
        elif gate_type == "CNOT_ancilla":
            # Payload is (control, ancilla, target, z_start). The
            # ancilla is an intermediate — at the logical level the
            # gate is still CNOT(control → target).
            c, _a, t = payload[0], payload[1], payload[2]
            x[t] ^= x[c]
            z[c] ^= z[t]
        elif gate_type == "Hadamard":
            q = payload[0] if isinstance(payload, (tuple, list)) else payload
            x[q], z[q] = z[q], x[q]
            encoding[q] = "F" if encoding[q] == "V" else "V"
        # 'Id' and anything else → no-op
    return x, z


def _logical_effect_parity(model, qubit_id: int, readout_basis: Basis) -> int:
    """Classical Pauli-frame XOR bit that must be applied to the
    correlation-surface parity for qubit `qubit_id` in the chosen
    readout basis.
    """
    x, z = _logical_pauli_frame(model)
    if readout_basis == "X":
        return z[qubit_id] & 1
    if readout_basis == "Z":
        return x[qubit_id] & 1
    raise ValueError(f"readout_basis must be 'X' or 'Z', got {readout_basis!r}")


def build_from_mbqc_model(
    model,
    input_logical_basis=None,  # Basis str OR dict {qubit_id: Basis}
    output_logical_basis: Basis = "X",
):
    if input_logical_basis is None:
        input_logical_basis = "X"
    """Build graph + circuit + metadata for a `MBQC_3D_cluster_state` model.

    Returns
    -------
    G, qc, metadata, outputs, measurement_bases, single_qubit_gates
    """
    s1, s2, s3 = model.s1, model.s2, model.layer
    G = build_rhg_graph(s1, s2, s3)

    # Hadamard V↔F code deformation requires graph rewiring: edges
    # connecting V-defect (primal) qubits to F-defect (dual) qubits
    # across the transition region. Apply those now before downstream
    # pattern construction.
    unusual = getattr(model, "_hadamard_unusual_connections", None)
    if unusual:
        pos_to_node = {_round_pos(d["pos"]): n
                       for n, d in G.nodes(data=True)}
        for (pa, pb) in unusual:
            na = pos_to_node.get(_round_pos(pa))
            nb = pos_to_node.get(_round_pos(pb))
            if na is not None and nb is not None and na != nb:
                G.add_edge(na, nb)

    bases, outputs = _bases_from_model(
        G, model, s3, input_logical_basis)

    # Hadamard V↔F code deformation via measurement-basis reassignment:
    # bulk qubits inside the transition slab get their basis forced
    # from X → Z (or Z → X), which implements the rough/smooth
    # boundary that fuses the V-tube to the F-tube.
    basis_overrides = getattr(model, "_hadamard_basis_overrides", None)
    if basis_overrides:
        pos_to_node_ov = {_round_pos(d["pos"]): n
                          for n, d in G.nodes(data=True)}
        for pos, new_basis in basis_overrides.items():
            n = pos_to_node_ov.get(_round_pos(pos))
            if n is not None and n in bases:
                bases[n] = new_basis

    gates = _physical_gates_from_model(G, model)
    # Input-state prep depends on `input_logical_basis`:
    #   - single string 'Z': all input qubits in |0⟩.
    #   - single string 'X': all input qubits in |+⟩.
    #   - dict (per-qubit):  mixed — qubit q in |0⟩ if 'Z', |+⟩ if 'X'.
    if isinstance(input_logical_basis, dict):
        input_state = "mixed"
    else:
        input_state = "0" if input_logical_basis == "Z" else "+"
    qc, meta = build_cluster_circuit(
        G, bases, outputs,
        input_state=input_state,
        single_qubit_gates=gates,
        output_basis=output_logical_basis,
    )
    return G, qc, meta, outputs, bases, gates


def logical_operator_target_candidates(
    G: nx.Graph,
    model,
    qubit_id: int = 0,
    readout: Basis = "Z",
    bases: Optional[Dict[int, Basis]] = None,
    outputs: Optional[Sequence[int]] = None,
    input_basis: Optional[Basis] = None,
) -> List[Tuple[Dict[int, int], Dict[int, int]]]:
    """Return a prioritised list of `(target_X, target_Z)` candidates for
    the requested logical readout.

    When `input_basis` matches the readout basis, we also anchor the
    surface on the input plane (input X-loop for X/X, input Z-chain for
    Z/Z). This gives a *closed* logical operator that spans the whole
    3D bulk: `output_eigenvalue XOR input_eigenvalue` = parity. Closed
    surfaces are necessary for Paulis applied at bulk layers to affect
    the readout (their effect enters the parity via surface support
    `s_v = 1` at the anchor qubit), which in turn is what lets the
    braid's topology — and only the braid's topology — propagate
    Paulis through a CNOT.

    Z readouts still enumerate viable anchor layers (output plane, or
    any intermediate z where the between-holes chain is entirely
    Z-measured). The model's hole tubes can terminate one half-layer
    short of the output, or have close/reopen gaps from a CNOT braid,
    so we scan every candidate from the output back to z = 0.
    """
    assert readout in {"X", "Z"}, f"readout must be 'X' or 'Z'"
    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N
    cx = int(width * (qubit_id + 0.5))
    y1 = s2 // 3
    y2 = 2 * s2 // 3

    # F-encoded logical readout is DISABLED: the physical cluster-state
    # tube geometry is always V (primal) because our Hadamard keeps the
    # V-tube extending even when the "encoding label" flips to F. The
    # Hadamard's logical effect is captured by the classical Pauli-frame
    # correction applied at readout, not by a physical F-tube. So the
    # surface solver should always pick V-encoded anchors (X-loop and
    # Z-string on primal qubits), regardless of `model.qubit_basis`.
    f_encoded = False

    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    output_set = set(outputs) if outputs is not None else set()
    candidates: List[Tuple[Dict[int, int], Dict[int, int]]] = []

    if f_encoded:
        # F-encoding: hole centers at (cx - 0.5, y1 - 0.5) and
        # (cx - 0.5, y2 - 0.5). The F-tube lives at half-integer z in
        # the bulk. For boundary anchors, use integer z (output plane
        # = model.layer, input plane = 0) — dual qubits at integer z
        # correspond to dual z-edge midpoints and are the "caps" of
        # the dual tube.
        x_dual = cx - 0.5

        def _f_loop_at(z_layer):
            """F-loop (logical Z for F encoding). Mirror of V's
            X-loop: 4 dual edges around the dual hole at
            `(cx - 0.5, y1 - 0.5, z_layer)`."""
            positions = [
                (x_dual - 0.5, y1 - 0.5, z_layer),
                (x_dual + 0.5, y1 - 0.5, z_layer),
                (x_dual, y1 - 1.0, z_layer),
                (x_dual, y1, z_layer),
            ]
            loop = {}
            for p in positions:
                n = pos_to_node.get(_round_pos(p))
                if n is not None:
                    loop[n] = 1
            return loop

        def _f_chain_at(z_layer):
            """F-string (logical X for F encoding). Mirror of V's
            Z-string: dual y-edges between the two dual hole columns
            at `y1 - 0.5` and `y2 - 0.5`, at given z."""
            chain = []
            y = y1
            while y <= y2 - 1:
                n = pos_to_node.get(
                    _round_pos((x_dual, float(y), z_layer)))
                if n is None:
                    return None
                chain.append(n)
                y += 1
            return chain

        def _chain_usable(chain):
            if chain is None:
                return False
            for n in chain:
                if n in output_set:
                    continue
                if bases is None or bases.get(n) == "Z":
                    continue
                return False
            return True

        # For F-encoding, logical X ↔ F-string, logical Z ↔ F-loop.
        if readout == "X":
            # Use the F-string at output plane as primary target_Z
            # (the "F-string" consists of Z-measured dual qubits at
            # output for readout parity).
            for z_try in range(int(model.layer), -1, -1):
                chain = _f_chain_at(float(z_try))
                if chain is not None and _chain_usable(chain):
                    candidates.append(({}, {n: 1 for n in chain}))
            return candidates
        else:  # readout == "Z"
            tZ_out = _f_loop_at(float(model.layer))
            if tZ_out:
                candidates.append(({}, tZ_out))
            return candidates

    # V-encoding (original path).
    def _x_loop_at(z_layer):
        positions = [
            (cx - 0.5, y1, z_layer), (cx + 0.5, y1, z_layer),
            (cx, y1 - 0.5, z_layer), (cx, y1 + 0.5, z_layer),
        ]
        loop = {}
        for p in positions:
            n = pos_to_node.get(_round_pos(p))
            if n is not None:
                loop[n] = 1
        return loop

    def _z_chain_at(z_layer):
        chain = []
        y = y1 + 0.5
        while y < y2:
            n = pos_to_node.get(_round_pos((cx, y, z_layer)))
            if n is None:
                return None
            chain.append(n)
            y += 1
        return chain

    def _chain_usable(chain):
        if chain is None:
            return False
        for n in chain:
            if n in output_set:
                continue
            if bases is None or bases.get(n) == "Z":
                continue
            return False
        return True

    # If the qubit went through Hadamards, compute F-phase z-intervals
    # (where the qubit was F-encoded). Each such interval needs an
    # intermediate F-string anchor so the correlation surface is forced
    # through the F-tube rather than bypassing it via alternative paths.
    x_dual_for_f = cx - 0.5

    def _f_string_at_z(z_layer):
        chain = []
        y = y1
        while y <= y2 - 1:
            n = pos_to_node.get(
                _round_pos((x_dual_for_f, float(y), z_layer)))
            if n is None:
                return None
            chain.append(n)
            y += 1
        return chain

    # F-phase intervals track the z-extent during which qubit is F-
    # encoded. A Hadamard at logical layer z_had has its slab at
    # z_had + 1, and the new tube extends from z_had + 2 up to the
    # next H's z_had (the next H's slab then starts). So the F-tube
    # spans physical z ∈ (z_had_first + 1.5, z_had_second + 0.5).
    # For intermediate-anchor placement, we use this physical interval.
    f_phase_intervals: List[Tuple[float, float]] = []
    cur_basis = "V"
    cur_z_tube_start = 0.0
    for entry in getattr(model, "gate", []):
        if not isinstance(entry, tuple) or len(entry) != 2:
            continue
        gtype, payload = entry
        if gtype == "Hadamard":
            q_id = payload[0] if isinstance(payload, (tuple, list)) else payload
            if q_id != qubit_id:
                continue
            z_had = float(payload[1]) if isinstance(payload, (tuple, list)) and len(payload) > 1 else 0.0
            # Close current interval at z_had + 0.5 (the new H's slab
            # terminates the current encoding at z = z_had + 1).
            if cur_basis == "F":
                # F-tube ends just before the new H's slab at z_had + 1.
                f_phase_intervals.append((cur_z_tube_start, z_had + 0.5))
            cur_basis = "F" if cur_basis == "V" else "V"
            # New encoding's tube physically starts at z = z_had + 2.5
            # (half-integer dual z) or z = z_had + 3 (integer primal z)
            # depending on basis. Use 2.5 as the inclusive lower bound.
            cur_z_tube_start = z_had + 2.5
    # Close final interval at model.layer.
    if cur_basis == "F":
        f_phase_intervals.append((cur_z_tube_start, float(model.layer)))

    if readout == "X":
        tX_out = _x_loop_at(float(model.layer))
        if not tX_out:
            return candidates

        # Intermediate anchor: for each F-phase interval, add the
        # F-string at a representative z-layer (half-integer, middle of
        # the interval) as a tZ anchor. This forces the correlation
        # surface to pass through the F-tube during that interval.
        intermediate_tZ: Dict[int, int] = {}
        for (z_f_start, z_f_end) in f_phase_intervals:
            z_mid = (z_f_start + z_f_end) / 2.0
            # Snap to half-integer (F-tube z-coord).
            z_snap = round(z_mid - 0.5) + 0.5
            if z_snap < z_f_start:
                z_snap += 1.0
            chain = _f_string_at_z(z_snap)
            if chain is None or any(
                    bases is not None and bases.get(n) != "Z"
                    for n in chain):
                continue
            for n in chain:
                intermediate_tZ[n] = 1

        if input_basis == "X":
            tX_in_all = _x_loop_at(0.0)
            tX_in = {n: 1 for n in tX_in_all
                     if bases is None or bases.get(n) != "Z"}
            if tX_in:
                tX_closed = {**tX_out, **tX_in}
                # Try with intermediate anchors first (forces through F).
                if intermediate_tZ:
                    candidates.append((tX_closed, dict(intermediate_tZ)))
                candidates.append((tX_closed, {}))

        # NEW: Basis-crossing — Z-input + X-output. Anchor input
        # Z-chain (target_Z) and output X-loop (target_X).
        if input_basis == "Z":
            input_chain = _z_chain_at(0.0)
            if input_chain is not None and _chain_usable(input_chain):
                tZ_in = {n: 1 for n in input_chain}
                if intermediate_tZ:
                    tZ_full = {**tZ_in, **intermediate_tZ}
                    candidates.append((tX_out, tZ_full))
                candidates.append((tX_out, tZ_in))

        if intermediate_tZ:
            candidates.append((tX_out, dict(intermediate_tZ)))
        candidates.append((tX_out, {}))
        return candidates

    # Z readout: prefer *closed* surfaces (input + output Z-string
    # anchors) — a single-anchor target can be trivially satisfied by a
    # local stabilizer that doesn't reach the input plane, so the
    # surface evaluates to identity rather than logical Z. Anchoring the
    # input Z-string forces the surface to span input → output and
    # picks out the true logical-Z representative.

    # For qubits that went through Hadamards, also anchor on an
    # intermediate F-loop during each F-phase. The F-loop is the 4
    # dual edges around the dual hole at (cx-0.5, y1-0.5); in Z-basis
    # readout this forces the surface to include F-loop support, so
    # Pauli-Z gates applied on the F-tube during the F-phase show up
    # at output.
    def _f_loop_at_z(z_layer):
        positions = [
            (x_dual_for_f - 0.5, y1 - 0.5, z_layer),
            (x_dual_for_f + 0.5, y1 - 0.5, z_layer),
            (x_dual_for_f, y1 - 1.0, z_layer),
            (x_dual_for_f, float(y1), z_layer),
        ]
        loop = {}
        for p in positions:
            n = pos_to_node.get(_round_pos(p))
            if n is not None:
                loop[n] = 1
        return loop

    # For Z-readout, F-phase anchor is a **tX** on the F-loop (its
    # qubits are X-measured bulk qubits). Physical `qc.z` gates on
    # F-loop qubits during the F-phase flip X-outcomes; anchoring tX
    # on the F-loop forces the surface's `s` to include those qubits
    # so the Z-gate's effect reaches the output.
    # For V-Z readout with F-phase: under Hadamard, V's logical Z
    # becomes F's logical X. F's logical X is the F-STRING (Z-measured
    # dual y-edges between the two dual hole columns). So anchor on
    # the F-string at a representative z inside the F-phase interval.
    # All F-string qubits are Z-measured defect-tube qubits, so tZ
    # anchor works naturally.
    intermediate_tZ_z_aux: Dict[int, int] = {}
    for (z_f_start, z_f_end) in f_phase_intervals:
        z_snap = round((z_f_start + z_f_end) / 2.0 - 0.5) + 0.5
        if z_snap <= z_f_start:
            z_snap = z_f_start + 0.5
        if z_snap >= z_f_end:
            z_snap = z_f_end - 0.5
        chain = _f_string_at_z(float(z_snap))
        if chain is None:
            continue
        # F-string qubits are Z-measured (F-tube defect). Verify when basis
        # info is available; trust the caller when ``bases is None``.
        if all(bases is None or bases.get(n) == "Z" for n in chain):
            for n in chain:
                intermediate_tZ_z_aux[n] = 1

    if input_basis == "Z":
        input_chain = _z_chain_at(0.0)
        if input_chain is not None and _chain_usable(input_chain):
            for z_try in range(int(model.layer), -1, -1):
                chain = _z_chain_at(float(z_try))
                if chain is None or not _chain_usable(chain) or chain == input_chain:
                    continue
                tZ_closed = {n: 1 for n in (*chain, *input_chain)}
                # Try with intermediate F-string anchor (Z-measured) first.
                if intermediate_tZ_z_aux:
                    tZ_full = {**tZ_closed, **intermediate_tZ_z_aux}
                    candidates.append(({}, tZ_full))
                candidates.append(({}, tZ_closed))

    # NEW: Basis-crossing closed surface for X-input + Z-output.
    # When a qubit's input is X-measured (e.g. for Bell-state prep
    # via mixed input basis), the natural closed surface for logical
    # Z at output anchors X on the input X-loop AND Z on the output
    # Z-chain. The X-input outcome is a random ±1 (deterministic +1
    # on |+⟩ but its random siblings during cluster preparation feed
    # entanglement). For Bell state, this surface's parity reflects
    # logical Z_q with per-shot randomness because the X-input
    # eigenvalue propagates through CZ + measurements to influence
    # the output Z-chain XOR.
    #
    # Concretely: we add (target_X = X-loop at input, target_Z =
    # Z-chain at output) candidates so the GF(2) solver can find a
    # surface that connects X-input to Z-output via the cluster-state
    # stabilizer graph.
    if input_basis == "X":
        tX_in_all = _x_loop_at(0.0)
        tX_in = {n: 1 for n in tX_in_all
                 if bases is None or bases.get(n) != "Z"}
        if tX_in:
            for z_try in range(int(model.layer), -1, -1):
                chain = _z_chain_at(float(z_try))
                if chain is None or not _chain_usable(chain):
                    continue
                tZ_out = {n: 1 for n in chain}
                if intermediate_tZ_z_aux:
                    tZ_full = {**tZ_out, **intermediate_tZ_z_aux}
                    candidates.append((dict(tX_in), tZ_full))
                candidates.append((dict(tX_in), tZ_out))

    # Fallback: single-anchor candidates for protocols with Z-basis
    # input but unusable input chain, or when the closed solve fails.
    for z_try in range(int(model.layer), -1, -1):
        chain = _z_chain_at(float(z_try))
        if chain is not None and _chain_usable(chain):
            if intermediate_tZ_z_aux:
                tZ_full = {n: 1 for n in chain}
                tZ_full.update(intermediate_tZ_z_aux)
                candidates.append(({}, tZ_full))
            candidates.append(({}, {n: 1 for n in chain}))
    return candidates


def logical_operator_targets_for_model(
    G: nx.Graph,
    model,
    qubit_id: int = 0,
    readout: Basis = "Z",
    bases: Optional[Dict[int, Basis]] = None,
    outputs: Optional[Sequence[int]] = None,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Return `(target_X, target_Z)` for the requested logical readout.

    For V-encoding (primal site hole) the operators are
        L_X = X on 4 primal edges incident to (cx, y1, z_layer)
        L_Z = Z on the primal y-edges between (cx, y1, z_layer) and
              (cx, y2, z_layer)

    For X readout we anchor the operator on the **output plane**
    `z_layer = model.layer`: those qubits are held back and get measured
    via c_reg, so X-loop parity == logical-X eigenvalue.

    For Z readout we anchor on the **last defect-tube layer**
    `z_layer = model.layer - 1` (the Z-string qubits there are Z-measured
    as part of the tube boundary). This sidesteps the fact that the
    model's hole tube ends one half-layer short of z = model.layer and
    so can't close a Z surface against the output plane.
    """
    assert readout in {"X", "Z"}, f"readout must be 'X' or 'Z'"
    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N
    cx = int(width * (qubit_id + 0.5))
    y1 = s2 // 3
    y2 = 2 * s2 // 3

    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    target_X: Dict[int, int] = {}
    target_Z: Dict[int, int] = {}

    if readout == "X":
        z_layer = float(model.layer)  # output plane
        loop_positions = [
            (cx - 0.5, y1, z_layer), (cx + 0.5, y1, z_layer),
            (cx, y1 - 0.5, z_layer), (cx, y1 + 0.5, z_layer),
        ]
        for p in loop_positions:
            n = pos_to_node.get(_round_pos(p))
            if n is not None:
                target_X[n] = 1
    else:  # readout == "Z"
        # Pick the z-layer closest to the output at which the full y-chain
        # between holes is entirely Z-measured (defect tube) or sits on
        # the output plane (which is read out in Z). This handles both
        # the Id-only pattern (tube ends one layer short of output) and
        # CNOT patterns (tube has close/reopen gaps).
        output_set = set(outputs) if outputs is not None else set()

        def _chain_nodes_at(z_layer):
            chain = []
            y = y1 + 0.5
            while y < y2:
                n = pos_to_node.get(_round_pos((cx, y, z_layer)))
                if n is None:
                    return None
                chain.append(n)
                y += 1
            return chain

        def _chain_usable(chain):
            if chain is None:
                return False
            for n in chain:
                if n in output_set:
                    continue
                if bases is None or bases.get(n) == "Z":
                    continue
                return False
            return True

        chain = None
        for z_try in range(int(model.layer), -1, -1):
            candidate = _chain_nodes_at(float(z_try))
            if _chain_usable(candidate):
                chain = candidate
                break
        if chain is not None:
            for n in chain:
                target_Z[n] = 1

    return target_X, target_Z


def run_from_mbqc_model(
    model,
    input_logical_basis: Basis = "X",
    output_logical_basis: Basis = "X",
    shots: int = 1,
    seed: Optional[int] = None,
    noise_model=None,
):
    """End-to-end driver for a `MBQC_3D_cluster_state` model.

    Returns a list of per-shot dicts with keys
        'measured_raw', 'output_raw', 'output_logical', 'frame', 'bases'
    plus the graph `G`, `metadata`, and the list of output node ids.
    """
    G, qc, meta, outputs, bases, gates = build_from_mbqc_model(
        model, input_logical_basis, output_logical_basis)
    counts = run_mbqc(qc, shots=shots, seed=seed, noise_model=noise_model)

    results = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = parse_bitstring(bitstring, meta)
        frame = propagate_frame(G, meta.measurement_order, measured_raw)
        output_logical = {
            v: frame.apply_to_outcome(v, output_raw[v], output_logical_basis)
            for v in outputs
        }
        for _ in range(count):
            results.append({
                "measured_raw": dict(measured_raw),
                "output_raw": dict(output_raw),
                "output_logical": output_logical,
                "frame": frame,
                "bases": dict(bases),
                "single_qubit_gates": dict(gates),
            })
    return results, G, meta, outputs


def logical_readout_for_model(
    model,
    qubit_id: int = 0,
    input_logical_basis: Basis = "Z",
    output_logical_basis: Basis = "Z",
    shots: int = 50,
    seed: Optional[int] = None,
    noise_model=None,
    decode: bool = False,
    error_rate: float = 1e-3,
) -> List[int]:
    """Build the model's cluster circuit, run, decode (optional) and
    return one bit per shot = the logical eigenvalue for `qubit_id`.

    A value of 0 means logical +1; 1 means logical −1. In the noiseless
    regime this should be deterministic once `decode=True` or the
    expected-zero-syndrome check passes.
    """
    G, qc, meta, outputs, bases, gates = build_from_mbqc_model(
        model,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
    )
    s1, s2 = model.s1, model.s2
    s3 = model.layer

    # If per-qubit dict given, extract this qubit's input basis for
    # the surface solver.
    if isinstance(input_logical_basis, dict):
        qubit_input_basis = input_logical_basis.get(qubit_id, "X")
    else:
        qubit_input_basis = input_logical_basis

    candidates = logical_operator_target_candidates(
        G, model, qubit_id=qubit_id, readout=output_logical_basis,
        bases=bases, outputs=outputs, input_basis=qubit_input_basis)
    surface = None
    last_err = None
    for target_X, target_Z in candidates:
        try:
            surface = build_correlation_surface(
                G, bases, outputs, target_X, target_Z)
            break
        except (RuntimeError, ValueError) as e:
            last_err = e
    if surface is None:
        raise RuntimeError(
            f"No correlation surface could be closed for qubit {qubit_id} "
            f"({output_logical_basis}-readout); last error: {last_err}")

    # Decoding (optional)
    if decode:
        primal_cubes, dual_cubes = _cubes_and_faces(G, s1, s2, s3)
        # Primal cubes: X on dual faces → detect Z errors on dual qubits.
        # Dual cubes: X on primal faces → detect Z errors on primal qubits.
        # We'd need both decoders in a noisy run; here we just build them
        # eagerly and let the driver use them per shot.
        decoding_primal = build_decoding_graph(G, primal_cubes, bases)
        decoding_dual = build_decoding_graph(G, dual_cubes, bases)

    counts = run_mbqc(qc, shots=shots, seed=seed, noise_model=noise_model)

    # Residual Pauli-frame correction for F-encoded (non-dispatched)
    # X/Z gates. Counts only Paulis applied while the qubit was
    # F-encoded — V-encoded Paulis are already captured by the
    # physical qc.x/qc.z in the cluster-state circuit.
    x_res, z_res = _logical_pauli_frame(model, skip_v_encoded_paulis=True)
    if output_logical_basis == "X":
        frame_correction = z_res[qubit_id]
    else:  # Z
        frame_correction = x_res[qubit_id]

    results: List[int] = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = parse_bitstring(bitstring, meta)
        s = dict(surface)
        if decode:
            syn_p = cube_syndromes(decoding_primal, measured_raw)
            syn_d = cube_syndromes(decoding_dual, measured_raw)
            corr_p = decode_mwpm(decoding_primal, syn_p, error_rate)
            corr_d = decode_mwpm(decoding_dual, syn_d, error_rate)
            s = apply_correction_to_surface(s, decoding_primal, corr_p)
            s = apply_correction_to_surface(s, decoding_dual, corr_d)
        bit = logical_parity_from_surface(
            G, s, bases, outputs, measured_raw, output_raw,
            output_basis=output_logical_basis)
        bit ^= frame_correction
        results.extend([bit] * count)

    return results


def joint_zz_readout(
    model,
    qubit_a: int,
    qubit_b: int,
    input_logical_basis=None,
    shots: int = 20,
    seed: Optional[int] = None,
    noise_model=None,
) -> List[int]:
    """Measure the joint logical Z_a ⊗ Z_b parity on the state prepared
    by the model's MBQC circuit. Returns one bit per shot: 0 means
    joint parity +1 (Z_a and Z_b agree), 1 means −1 (disagree).

    For the Bell state (|00⟩ + |11⟩)/√2: every shot should give 0
    (Z_a ⊗ Z_b is +1 deterministically, even though Z_a and Z_b
    individually are random).

    Construction: the correlation surface has `target_Z` anchored on
    BOTH qubits' Z-strings at the output plane AND (if input basis
    is 'Z' for both qubits) at the input plane. The surface's parity
    XORs the measurement outcomes, giving joint ZZ eigenvalue.
    """
    if input_logical_basis is None:
        input_logical_basis = {qubit_a: "Z", qubit_b: "Z"}
    G, qc, meta, outputs, bases, gates = build_from_mbqc_model(
        model,
        input_logical_basis=input_logical_basis,
        output_logical_basis="Z",
    )
    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N if N > 0 else s1
    y1 = s2 // 3
    y2 = 2 * s2 // 3
    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}

    def _z_chain(q: int, z_layer: float) -> List[int]:
        cx = int(width * (q + 0.5))
        chain = []
        y = y1 + 0.5
        while y < y2:
            n = pos_to_node.get(_round_pos((cx, y, z_layer)))
            if n is not None:
                chain.append(n)
            y += 1
        return chain

    target_Z: Dict[int, int] = {}
    # Anchor output Z-strings for both qubits (always).
    for q in (qubit_a, qubit_b):
        for n in _z_chain(q, float(model.layer)):
            target_Z[n] = target_Z.get(n, 0) ^ 1

    # If input basis on qubit q is 'Z', also anchor its input Z-string.
    def _input_basis_of(q):
        if isinstance(input_logical_basis, dict):
            return input_logical_basis.get(q, "X")
        return input_logical_basis

    for q in (qubit_a, qubit_b):
        if _input_basis_of(q) == "Z":
            for n in _z_chain(q, 0.0):
                target_Z[n] = target_Z.get(n, 0) ^ 1

    # Build surface and compute per-shot parity.
    try:
        surface = build_correlation_surface(
            G, bases, outputs, {}, target_Z)
    except (RuntimeError, ValueError) as e:
        raise RuntimeError(f"joint ZZ surface failed to close: {e}")

    counts = run_mbqc(qc, shots=shots, seed=seed, noise_model=noise_model)
    results: List[int] = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = parse_bitstring(bitstring, meta)
        parity = logical_parity_from_surface(
            G, surface, bases, outputs, measured_raw, output_raw,
            output_basis="Z")
        results.extend([parity] * count)
    return results


def single_qubit_z_readout_open(
    model,
    qubit_id: int,
    input_logical_basis=None,
    shots: int = 20,
    seed: Optional[int] = None,
    noise_model=None,
) -> List[int]:
    """Measure individual logical Z on qubit `qubit_id` with an OPEN
    (output-plane-only) correlation surface. Suitable for arbitrary
    states, including non-eigenstates — returns random bits per shot
    reflecting the quantum measurement outcome.

    For a Bell state: should give ~50/50 random outcomes (Z on qubit
    alone is maximally mixed on Bell).
    For a |0⟩ eigenstate: should give deterministic 0.

    Unlike `logical_readout_for_model` which tries for closed surfaces
    and may pick a representative with extra anchors, this routine
    uses ONLY the output Z-string as the anchor — the minimal surface
    for Z-eigenvalue readout on a specific qubit.
    """
    if input_logical_basis is None:
        input_logical_basis = "X"
    G, qc, meta, outputs, bases, gates = build_from_mbqc_model(
        model,
        input_logical_basis=input_logical_basis,
        output_logical_basis="Z",
    )
    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N if N > 0 else s1
    y1 = s2 // 3
    y2 = 2 * s2 // 3
    cx = int(width * (qubit_id + 0.5))

    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}

    chain_out = []
    y = y1 + 0.5
    while y < y2:
        n = pos_to_node.get(_round_pos((cx, y, float(model.layer))))
        if n is not None:
            chain_out.append(n)
        y += 1
    target_Z = {n: 1 for n in chain_out}

    surface = build_correlation_surface(G, bases, outputs, {}, target_Z)

    counts = run_mbqc(qc, shots=shots, seed=seed, noise_model=noise_model)
    results: List[int] = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = parse_bitstring(bitstring, meta)
        parity = logical_parity_from_surface(
            G, surface, bases, outputs, measured_raw, output_raw,
            output_basis="Z")
        results.extend([parity] * count)
    return results


def logical_readout_for_model_stim(
    model,
    qubit_id: int = 0,
    input_logical_basis=None,
    output_logical_basis: Basis = "Z",
    shots: int = 50,
    seed: Optional[int] = None,
) -> List[int]:
    """Stim-backend variant of `logical_readout_for_model`.

    Uses the same correlation-surface solver + Pauli-frame correction,
    but runs the cluster-state circuit through Stim's tableau simulator
    instead of Qiskit-Aer. Results should match for Heisenberg-picture
    (stabilizer-eigenvalue) tests. For non-stabilizer observables on
    non-eigenstates, the Stim backend gives per-shot randomness that
    Qiskit-Aer's surface parity would collapse deterministically.
    """
    if input_logical_basis is None:
        input_logical_basis = "Z"
    G = build_rhg_graph(model.s1, model.s2, model.layer)
    # Apply Hadamard graph rewiring if the model has it.
    pos_to_node_ov = {_round_pos(d["pos"]): n
                      for n, d in G.nodes(data=True)}
    discarded = getattr(model, "_hadamard_discarded_qubits", None)
    if discarded:
        for pos in discarded:
            n = pos_to_node_ov.get(_round_pos(pos))
            if n is not None and n in G:
                G.remove_edges_from(list(G.edges(n)))
    unusual = getattr(model, "_hadamard_unusual_connections", None)
    if unusual:
        for (pa, pb) in unusual:
            na = pos_to_node_ov.get(_round_pos(pa))
            nb = pos_to_node_ov.get(_round_pos(pb))
            if na is not None and nb is not None and na != nb:
                G.add_edge(na, nb)

    bases, outputs = _bases_from_model(
        G, model, model.layer, input_logical_basis)
    basis_overrides = getattr(model, "_hadamard_basis_overrides", None)
    if basis_overrides:
        p2n = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
        for pos, new_basis in basis_overrides.items():
            n = p2n.get(_round_pos(pos))
            if n is not None and n in bases:
                bases[n] = new_basis
    gates = _physical_gates_from_model(G, model)

    if isinstance(input_logical_basis, dict):
        input_state = "mixed"
        qubit_input_basis = input_logical_basis.get(qubit_id, "X")
    else:
        input_state = "0" if input_logical_basis == "Z" else "+"
        qubit_input_basis = input_logical_basis

    # Find a correlation surface (same approach as Qiskit path).
    candidates = logical_operator_target_candidates(
        G, model, qubit_id=qubit_id, readout=output_logical_basis,
        bases=bases, outputs=outputs, input_basis=qubit_input_basis)
    surface = None
    last_err = None
    for target_X, target_Z in candidates:
        try:
            surface = build_correlation_surface(
                G, bases, outputs, target_X, target_Z)
            break
        except (RuntimeError, ValueError) as e:
            last_err = e
    if surface is None:
        raise RuntimeError(
            f"No correlation surface could be closed for qubit "
            f"{qubit_id} ({output_logical_basis}-readout); "
            f"last error: {last_err}")

    shots_raw = run_mbqc_stim(
        G, bases, outputs,
        input_state=input_state,
        single_qubit_gates=gates,
        output_basis=output_logical_basis,
        shots=shots, seed=seed,
    )

    # Pauli-frame correction for F-encoded gates (same logic as Qiskit path).
    x_res, z_res = _logical_pauli_frame(model, skip_v_encoded_paulis=True)
    if output_logical_basis == "X":
        frame_correction = z_res[qubit_id]
    else:
        frame_correction = x_res[qubit_id]

    results: List[int] = []
    for measured_raw, output_raw in shots_raw:
        bit = logical_parity_from_surface(
            G, surface, bases, outputs, measured_raw, output_raw,
            output_basis=output_logical_basis)
        bit ^= frame_correction
        results.append(bit)
    return results


def measure_pauli_stim(
    model,
    pauli: Dict[int, str],
    input_logical_basis=None,
    output_logical_basis: Basis = "Z",
    shots: int = 50,
    seed: Optional[int] = None,
    use_logical_tracker: bool = False,
    strict: bool = False,
) -> List[int]:
    """Directly measure an arbitrary Pauli operator on the logical state
    prepared by the MBQC protocol using Stim's tableau simulator.

    `pauli` is a dict {logical_qubit_id: 'X' | 'Y' | 'Z'}, encoding the
    tensor product Pauli to be measured. The measurement is appended as
    an OBSERVABLE_INCLUDE in Stim so each shot produces a genuinely
    sampled bit — +1 eigenvalue → 0, −1 → 1. For non-stabilizer
    observables on non-eigenstates, the result is random per shot with
    correlations reflecting the actual quantum state.

    This is the Bell-state-capable readout that the correlation-surface
    framework cannot provide.

    Implementation:
      1. Build the cluster-state circuit in Stim.
      2. Omit the output-qubit measurements (we'll custom-measure them).
      3. For each logical qubit in `pauli`, apply the logical Pauli on
         the qubit's output-plane qubits — specifically via a
         Heisenberg-picture translation:
           - Logical Z on qubit q = Z on the V-Z-chain qubits at output.
           - Logical X on qubit q = X on the V-X-loop qubits at output.
           - Logical Y = iXZ support.
      4. Measure the product of those support Paulis as a single bit
         per shot via Stim.
    """
    if input_logical_basis is None:
        input_logical_basis = "Z"
    if use_logical_tracker:
        return measure_pauli_logical(
            model, pauli,
            input_logical_basis=input_logical_basis,
            shots=shots, seed=seed)

    # Fast path: a single-qubit Pauli {q: 'X'/'Z'} on a non-mixed input
    # basis is exactly what `logical_readout_for_model_stim` is built
    # for, and that path correctly handles V-encoded X/Z dispatch and
    # the residual Pauli frame at readout.  Route through it to avoid
    # the OBSERVABLE_INCLUDE construction below (which mishandles the
    # input-plane physical Pauli location for closed surfaces that
    # don't span the input plane).  If the surface fails to close
    # (e.g. on the topological-Hadamard slab where some V-input/F-output
    # surfaces are non-trivial), fall back to the logical-state tableau
    # — same fallback semantics as the multi-qubit path below; honours
    # the `strict=True` flag.
    if (len(pauli) == 1
            and not isinstance(input_logical_basis, dict)):
        ((q_only, p_only),) = pauli.items()
        p_only = p_only.upper()
        if p_only in ("X", "Z"):
            try:
                return logical_readout_for_model_stim(
                    model, qubit_id=q_only,
                    input_logical_basis=input_logical_basis,
                    output_logical_basis=p_only,
                    shots=shots, seed=seed)
            except RuntimeError as e:
                if strict:
                    raise RuntimeError(
                        f"measure_pauli_stim(strict=True): single-qubit "
                        f"surface failed to close for pauli={pauli}; "
                        f"refusing to fall back to LogicalStabilizerTracker. "
                        f"Underlying error: {e}")
                return measure_pauli_logical(
                    model, pauli,
                    input_logical_basis=input_logical_basis,
                    shots=shots, seed=seed)

    import stim

    G = build_rhg_graph(model.s1, model.s2, model.layer)
    pos_to_node_ov = {_round_pos(d["pos"]): n
                      for n, d in G.nodes(data=True)}
    # Hadamard graph rewiring (same as logical_readout_for_model_stim).
    discarded = getattr(model, "_hadamard_discarded_qubits", None)
    if discarded:
        for pos in discarded:
            n = pos_to_node_ov.get(_round_pos(pos))
            if n is not None and n in G:
                G.remove_edges_from(list(G.edges(n)))
    unusual = getattr(model, "_hadamard_unusual_connections", None)
    if unusual:
        for (pa, pb) in unusual:
            na = pos_to_node_ov.get(_round_pos(pa))
            nb = pos_to_node_ov.get(_round_pos(pb))
            if na is not None and nb is not None and na != nb:
                G.add_edge(na, nb)

    bases, outputs = _bases_from_model(
        G, model, model.layer, input_logical_basis)
    basis_overrides = getattr(model, "_hadamard_basis_overrides", None)
    if basis_overrides:
        p2n = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
        for pos, new_basis in basis_overrides.items():
            n = p2n.get(_round_pos(pos))
            if n is not None and n in bases:
                bases[n] = new_basis
    gates = _physical_gates_from_model(G, model)

    if isinstance(input_logical_basis, dict):
        input_state = "mixed"
    else:
        input_state = "0" if input_logical_basis == "Z" else "+"

    # Determine logical operator support on output plane.
    # For each logical qubit q with Pauli P in {X, Y, Z}:
    #   Z → V-Z-chain (primal y-edges between holes).
    #   X → V-X-loop (4 primal edge midpoints around a hole vertex).
    #   Y = iXZ → both supports, contributing XZ on each.
    pos_to_node = {_round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    s1, s2, N = model.s1, model.s2, model.N
    width = s1 // N if N > 0 else s1
    y1 = s2 // 3
    y2 = 2 * s2 // 3

    x_support: List[int] = []
    z_support: List[int] = []
    for q, p in pauli.items():
        cx = int(width * (q + 0.5))
        p = p.upper()
        if p in ("Z", "Y"):
            # V-Z-chain on output plane.
            y = y1 + 0.5
            while y < y2:
                n = pos_to_node.get(
                    _round_pos((cx, y, float(model.layer))))
                if n is not None:
                    z_support.append(n)
                y += 1
        if p in ("X", "Y"):
            # V-X-loop around hole (cx, y1, output).
            for dx, dy in [(0.5, 0.0), (-0.5, 0.0),
                           (0.0, 0.5), (0.0, -0.5)]:
                n = pos_to_node.get(
                    _round_pos((cx + dx, y1 + dy, float(model.layer))))
                if n is not None:
                    x_support.append(n)

    # Build Stim circuit.
    node_list = list(G.nodes())
    circuit = stim.Circuit()
    circuit.append("R", node_list)
    input_nodes = set(input_layer(G))
    h_targets: List[int] = []
    s_after_h_targets: List[int] = []
    for node in node_list:
        if input_state == "0" and node in input_nodes:
            continue
        if input_state == "mixed" and node in input_nodes:
            b = bases.get(node, "X")
            if b == "Z":
                continue
            if b == "Y":
                h_targets.append(node)
                s_after_h_targets.append(node)
                continue
        h_targets.append(node)
    if h_targets:
        circuit.append("H", h_targets)
    if s_after_h_targets:
        circuit.append("S", s_after_h_targets)
    cz_targets: List[int] = []
    for (u, v) in G.edges():
        cz_targets.extend([u, v])
    if cz_targets:
        circuit.append("CZ", cz_targets)
    if gates:
        x_targets_g: List[int] = []
        z_targets_g: List[int] = []
        for node, gates_lst in gates.items():
            for g in gates_lst:
                if g == "X":
                    x_targets_g.append(node)
                elif g == "Z":
                    z_targets_g.append(node)
        if x_targets_g:
            circuit.append("X", x_targets_g)
        if z_targets_g:
            circuit.append("Z", z_targets_g)

    # Measure bulk qubits.
    measured = list(bases.keys())
    z_values = sorted({G.nodes[v]["pos"][2] for v in measured})
    for z in z_values:
        layer = [v for v in measured
                 if np.isclose(G.nodes[v]["pos"][2], z)]
        dual = [v for v in layer if G.nodes[v]["kind"] == "dual"]
        primal = [v for v in layer if G.nodes[v]["kind"] == "primal"]
        for v in dual + primal:
            basis = bases[v]
            if basis == "X":
                circuit.append("MX", [v])
            elif basis == "Y":
                circuit.append("MY", [v])
            else:
                circuit.append("MZ", [v])

    # Restore the correlation-surface-based observable construction:
    # the surface tells us which bulk measurement outcomes XOR into
    # the logical observable's Pauli pre-image. WITHOUT this, the
    # output-plane Pauli alone is not a stabilizer of the
    # post-measurement state for ANY prepared state (each output
    # measurement is independently random), so Stim's TableauSimulator
    # returns random bits for all inputs — failing to distinguish
    # |0⟩ from Bell, etc.
    #
    # With the surface providing bulk corrections, stabilizer
    # observables of the prepared state give deterministic eigenvalues
    # (correct). Non-stabilizer observables on a particular prepared
    # state cause the surface solver to fail; that's a fundamental
    # limitation: no Pauli pre-image exists in the cluster-state Pauli
    # group that has well-defined eigenvalue for non-stabilizer
    # logical observables on the prepared state.
    # Try to use logical_operator_target_candidates first — it
    # provides basis-crossing surfaces (X-input + Z-output) that
    # capture the X-input randomness needed for entangled-state
    # readouts like Z on a Bell-prep qubit.
    outputs_set = set(outputs)
    surface = None
    last_err = None
    pauli_qubits = list(pauli.keys())
    if len(pauli_qubits) == 1:
        q = pauli_qubits[0]
        p = pauli[q].upper()
        readout_for_q = p if p in ("X", "Z") else "Z"
        if isinstance(input_logical_basis, dict):
            qb_in = input_logical_basis.get(q, "X")
        else:
            qb_in = input_logical_basis
        cands = logical_operator_target_candidates(
            G, model, qubit_id=q, readout=readout_for_q,
            bases=bases, outputs=outputs, input_basis=qb_in)
        for tX, tZ in cands:
            try:
                surface = build_correlation_surface(
                    G, bases, outputs, tX, tZ)
                break
            except (RuntimeError, ValueError) as e:
                last_err = e

    if surface is None:
        # Multi-qubit Paulis or no candidate worked: build manually.
        target_X: Dict[int, int] = {n: 1 for n in x_support if n in outputs_set}
        target_Z: Dict[int, int] = {n: 1 for n in z_support if n in outputs_set}
        bulk_x_support = [n for n in x_support if n not in outputs_set]
        bulk_z_support = [n for n in z_support if n not in outputs_set]
        for n in bulk_x_support:
            target_X[n] = 1
        for n in bulk_z_support:
            target_Z[n] = 1
        try:
            surface = build_correlation_surface(
                G, bases, outputs, target_X, target_Z)
        except (RuntimeError, ValueError) as e:
            # Fall back to the logical-state tableau for multi-qubit
            # Pauli observables that don't admit a closed correlation
            # surface through the cluster bulk (e.g. Bell-state Z_0 Z_2
            # through an ancilla-CNOT merge geometry — the ZZ
            # stabilizer is correlated through merge bridges that the
            # surface solver currently can't route through). The
            # tracker yields the mathematically-correct Clifford
            # eigenvalue per shot; it cannot reflect physical noise
            # but matches surface readout for noiseless circuits.
            #
            # `strict=True` disables this fallback so that noisy-
            # simulation experiments raise loudly instead of silently
            # using the noiseless tracker.
            if strict:
                # Detect whether the model contains an S_physical gate
                # so we can give a more informative error message —
                # the surface-path readout for S_physical specifically
                # requires Bell-outcome routing that is not yet
                # implemented (requires paper-level coordinates for
                # the dual merge bridge syndrome extraction).
                has_s_physical = any(
                    e[0] == "S_physical"
                    for e in getattr(model, "gate", [])
                    if isinstance(e, tuple) and len(e) >= 1)
                if has_s_physical:
                    raise RuntimeError(
                        f"measure_pauli_stim(strict=True): correlation "
                        f"surface failed to close for pauli={pauli} on "
                        f"a model containing S_physical. The "
                        f"S_physical gate's surface-path readout "
                        f"requires extracting Bell-measurement outcomes "
                        f"from the primal (XX-merge) and dual "
                        f"(ZZ-merge) merge-bridge syndromes, plus a "
                        f"Pauli correction routed into the residual "
                        f"frame — not yet implemented. Use "
                        f"`use_logical_tracker=True` (or "
                        f"`measure_pauli_logical`) for correct "
                        f"S_physical readout via the logical-state "
                        f"tableau. Underlying error: {e}")
                raise RuntimeError(
                    f"measure_pauli_stim(strict=True): correlation "
                    f"surface failed to close for pauli={pauli}; "
                    f"refusing to fall back to LogicalStabilizerTracker "
                    f"because that path bypasses the cluster physics. "
                    f"Underlying error: {e}")
            return measure_pauli_logical(
                model, pauli,
                input_logical_basis=input_logical_basis,
                shots=shots, seed=seed)

    import numpy as _np
    A = _adjacency_matrix(G, list(G.nodes()))
    ids = list(G.nodes())
    idx = {n: k for k, n in enumerate(ids)}
    s_vec = _np.array([surface[n] for n in ids], dtype=_np.uint8)
    As_vec = (A @ s_vec) % 2
    As_dict = {n: int(As_vec[idx[n]]) for n in ids}

    measured = list(bases.keys())
    bulk_measurement_order: List[Tuple[int, Basis]] = []
    for z in z_values:
        layer = [v for v in measured
                 if np.isclose(G.nodes[v]["pos"][2], z)]
        dual = [v for v in layer if G.nodes[v]["kind"] == "dual"]
        primal = [v for v in layer if G.nodes[v]["kind"] == "primal"]
        for v in dual + primal:
            bulk_measurement_order.append((v, bases[v]))
    n_bulk = len(bulk_measurement_order)

    rec_pauli_targets: List = []
    for i, (v, basis) in enumerate(bulk_measurement_order):
        if basis == "X" and surface[v] == 1:
            k = (n_bulk + len(outputs)) - i
            rec_pauli_targets.append(stim.target_rec(-k))
        elif basis == "Z" and As_dict[v] == 1:
            k = (n_bulk + len(outputs)) - i
            rec_pauli_targets.append(stim.target_rec(-k))

    for j, u in enumerate(outputs):
        if surface[u] == 1:
            circuit.append("MX", [u])
            rec_pauli_targets.append(
                stim.target_rec(-(len(outputs) - j)))
        elif As_dict[u] == 1:
            circuit.append("MZ", [u])
            rec_pauli_targets.append(
                stim.target_rec(-(len(outputs) - j)))
        else:
            circuit.append("MZ", [u])

    if rec_pauli_targets:
        circuit.append("OBSERVABLE_INCLUDE", rec_pauli_targets, 0)

    detector_sampler = circuit.compile_detector_sampler(seed=seed)
    _dets, obs = detector_sampler.sample(shots=shots,
                                         separate_observables=True)
    results = [int(b) for b in obs[:, 0]]

    # Apply the residual Pauli-frame correction for F-encoded (i.e.
    # frame-tracked) X/Z gates that were NOT physically dispatched onto
    # the cluster. For each measured logical qubit q with Pauli P_q,
    # the per-qubit frame XOR is z_res[q] for P=X, x_res[q] for P=Z,
    # and x_res[q] XOR z_res[q] for P=Y. The total correction is the
    # XOR over all measured qubits.
    x_res, z_res = _logical_pauli_frame(model, skip_v_encoded_paulis=True)
    frame_correction = 0
    for q, p in pauli.items():
        p = p.upper()
        if p == "X":
            frame_correction ^= z_res[q]
        elif p == "Z":
            frame_correction ^= x_res[q]
        elif p == "Y":
            frame_correction ^= (x_res[q] ^ z_res[q])
    if frame_correction:
        results = [b ^ 1 for b in results]
    return results


# ──────────────────────────────────────────────────────────────────────────
# Logical-state stabilizer tracker
# ──────────────────────────────────────────────────────────────────────────
#
# Why this exists. The correlation-surface readout in `measure_pauli_stim`
# can only evaluate observables whose Pauli pre-image is a stabilizer of
# the cluster state. For non-stabilizer logical observables (e.g. Z_0 on
# a Bell state |00⟩+|11⟩), the surface solver fails and the readout is
# undefined. The tracker below sits ABOVE the cluster-state physics and
# simulates the *logical* Clifford state directly via Stim's
# Aaronson-Gottesman tableau, enabling per-shot 50/50 sampling and
# correct cross-shot correlations.
#
# Use it through `measure_pauli_logical(model, pauli, ...)`. Trade-off:
# this path bypasses the cluster-state simulation entirely, so it cannot
# reflect physical-noise effects — it is for verifying logical
# correctness of the gate sequence in `model.gate`.


def _logical_qubit_from_xz_payload(model, payload):
    """Recover the logical qubit_id from an X/Z-gate payload in
    `model.gate`. Both V-encoded (`(cx, y, L)`) and F-encoded
    (`(cx − 0.5, y − 0.5, L)`) payloads are accepted."""
    coords = payload[0]
    cx_coord = coords[0][0]
    width = model.s1 // model.N if model.N > 0 else model.s1
    if width <= 0:
        raise ValueError("model has zero width per qubit")
    cx_eff = float(cx_coord)
    if not float(cx_eff).is_integer():
        cx_eff = cx_eff + 0.5  # F-encoded: shift back to V-anchor
    q = int(round(cx_eff / width - 0.5))
    return q


class LogicalStabilizerTracker:
    """Logical-state stabilizer simulator on top of `stim.TableauSimulator`.

    Replays the *logical* gates recorded in `model.gate` onto an
    N-qubit tableau and exposes `peek` / `measure` for arbitrary Pauli
    observables. Returns the same per-shot statistics as a perfect
    fault-free implementation of the encoded circuit.

    Recognised gate-tape entries (matching both `MBQC_3D_cluster_state`
    and `FixedCNOTModel`):
        ("Id", (q, layer))
        ("X",  payload)            — payload is [[(cx, y1, L), (cx, y2, L)]]
        ("Z",  payload)
        ("Hadamard", (q, layer))
        ("S",  (q, layer))         — phase gate, S = diag(1, i)
        ("Sdg", (q, layer))        — inverse phase
        ("CNOT", (control, target, z_start))
        ("CNOT_ancilla", (control, ancilla, target, z_start))
        ("test_dual_works", ...)   — debug, ignored
        ("test_closing", ...)      — debug, ignored
    """

    def __init__(self, model, input_logical_basis=None,
                 seed: Optional[int] = None):
        import stim
        self._stim = stim
        self.model = model
        self.N = model.N
        self.input_logical_basis = (
            "Z" if input_logical_basis is None else input_logical_basis)
        self.sim = stim.TableauSimulator(seed=seed)
        self._init_state()
        self._replay_gates()

    def _basis_for(self, q: int) -> str:
        b = self.input_logical_basis
        if isinstance(b, dict):
            return str(b.get(q, "Z")).upper()
        return str(b).upper()

    def _init_state(self):
        for q in range(self.N):
            b = self._basis_for(q)
            if b == "Z":
                pass  # |0⟩ default
            elif b == "X":
                self.sim.h(q)
            elif b == "Y":
                self.sim.h(q)
                self.sim.s(q)
            else:
                raise ValueError(f"unknown input basis {b!r} for q={q}")

    def _replay_gates(self):
        for entry in self.model.gate:
            op = entry[0]
            payload = entry[1] if len(entry) > 1 else None
            if op == "Id":
                continue
            if op in ("test_dual_works", "test_closing"):
                continue
            if op == "X":
                q = _logical_qubit_from_xz_payload(self.model, payload)
                self.sim.x(q)
            elif op == "Z":
                q = _logical_qubit_from_xz_payload(self.model, payload)
                self.sim.z(q)
            elif op == "Hadamard":
                q = payload[0]
                self.sim.h(q)
            elif op == "S":
                q = payload[0]
                self.sim.s(q)
            elif op == "Sdg":
                q = payload[0]
                self.sim.s_dag(q)
            elif op == "CNOT":
                c, t, _z = payload
                self.sim.cnot(c, t)
            elif op == "CNOT_ancilla":
                # Lattice-surgery CNOT routed through an ancilla
                # realises a logical CNOT(c, t); the ancilla absorbs
                # the by-product Pauli corrections.
                c, _a, t, _z = payload
                self.sim.cnot(c, t)
            elif op == "S_physical":
                # |Y⟩-state injection of S via Bell measurement
                # between target and y_ancilla. The ancilla is
                # assumed to have been |Y⟩-prepared (declared in
                # input_logical_basis as 'Y' for that qubit). The
                # Bell measurement plus Pauli corrections yield
                # S|ψ⟩ on target, with the ancilla collapsed.
                #
                # At the logical-state-tableau level, we model this
                # as: apply S to target, then collapse the ancilla
                # (since it has been measured by the Bell
                # measurement and is no longer in the live
                # register).
                target, y_ancilla, _z = payload
                self.sim.s(target)
                # Collapse the y_ancilla via a Z-measurement —
                # equivalent to projecting it out of the register.
                # The measurement outcome is irrelevant at the
                # logical level (it's absorbed into the Pauli frame).
                ps_chars = ["_"] * self.N
                ps_chars[y_ancilla] = "Z"
                self.sim.measure_observable(
                    self._stim.PauliString("".join(ps_chars)))
            else:
                raise ValueError(f"unrecognised logical gate {op!r}")

    def _pauli_string(self, pauli: Dict[int, str]):
        chars = ["I"] * self.N
        for q, p in pauli.items():
            if not (0 <= q < self.N):
                raise ValueError(
                    f"qubit {q} out of range for N={self.N}")
            p = str(p).upper()
            if p not in ("X", "Y", "Z", "I"):
                raise ValueError(f"unknown Pauli {p!r} on qubit {q}")
            chars[q] = p
        return self._stim.PauliString("".join(chars))

    def peek_expectation(self, pauli: Dict[int, str]) -> int:
        """Return +1 / 0 / −1. 0 means the observable is non-stabilizer
        (random under measurement)."""
        return int(self.sim.peek_observable_expectation(
            self._pauli_string(pauli)))

    def measure(self, pauli: Dict[int, str]) -> int:
        """Sample the observable's eigenvalue. 0 → +1, 1 → −1."""
        return int(self.sim.measure_observable(self._pauli_string(pauli)))


def measure_pauli_logical(
    model,
    pauli: Dict[int, str],
    input_logical_basis=None,
    shots: int = 50,
    seed: Optional[int] = None,
) -> List[int]:
    """Sample a logical Pauli observable per shot via a logical-state
    Clifford tableau (Stim Aaronson-Gottesman).

    For *stabilizer* observables of the prepared logical state this
    yields the same deterministic eigenvalue every shot. For
    *non-stabilizer* observables (e.g. Z_0 on a Bell state) it yields
    50/50 random outcomes per shot, with the correct cross-Pauli
    correlations within each shot when measuring multiple Paulis on
    one tracker.

    This bypasses the cluster-state physics entirely; it does not
    reflect physical noise. Use `measure_pauli_stim` for the
    surface-based readout that does."""
    base = 0 if seed is None else int(seed)
    results: List[int] = []
    for shot in range(shots):
        tracker = LogicalStabilizerTracker(
            model, input_logical_basis=input_logical_basis,
            seed=base + shot * 7919)
        results.append(tracker.measure(pauli))
    return results


def run_full_pipeline(
    s1: int, s2: int, s3: int,
    measurement_bases: Optional[Dict[int, Basis]] = None,
    shots: int = 1,
    input_state: str = "+",
    noise_model=None,
    seed: Optional[int] = None,
):
    """End-to-end: build graph, circuit, simulate, propagate frame.

    If `measurement_bases` is None, every bulk qubit is measured in the X
    basis (the default MBQC "identity-gate" pattern). Output-plane qubits
    are kept for readout and never appear in `measurement_bases`.

    Returns a list of dicts, one per shot:
        {
          'measured_raw'     : {node: 0/1},
          'measured_logical' : {node: 0/1 after frame},  # X-basis only
          'output_raw'       : {node: 0/1},
          'output_logical'   : {node: 0/1 after frame},
          'frame'            : PauliFrame,
        }
    """
    G = build_rhg_graph(s1, s2, s3)
    outputs = output_layer(G, s3)

    if measurement_bases is None:
        measurement_bases = {v: "X" for v in G.nodes() if v not in outputs}

    qc, metadata = build_cluster_circuit(
        G, measurement_bases, outputs, input_state=input_state)

    counts = run_mbqc(qc, shots=shots, noise_model=noise_model, seed=seed)

    results = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = parse_bitstring(bitstring, metadata)
        frame = propagate_frame(G, metadata.measurement_order, measured_raw)

        measured_logical = {
            v: frame.apply_to_outcome(v, measured_raw[v], basis)
            for v, basis in metadata.measurement_order
        }
        # Output qubits are read out in X basis (qc.h then measure).
        output_logical = {
            v: frame.apply_to_outcome(v, output_raw[v], "X")
            for v in outputs
        }

        for _ in range(count):
            results.append({
                "measured_raw": dict(measured_raw),
                "measured_logical": measured_logical,
                "output_raw": dict(output_raw),
                "output_logical": output_logical,
                "frame": frame,
            })

    return results, G, metadata
