"""The MBQC gate model: MBQC_3D_cluster_state.

N logical qubits laid out along x on the RHG lattice ("V" = primal/vertex
encoding, "F" = dual/face). Each gate method (`Id`, `X`, `Z`, `CNOT`,
`CNOT_compact_legacy`, `Hadamard_dislocation`, `Hadamard_halfcell`,
`inject_state`, `S_rebit`, ...) appends one or more layers of defect-tube
geometry (via utils/gate_geometry.py) and advances `self.layer`.

The model is consumed by utils/pipeline.run_error_corrected.

The paper's gates are `CNOT_ft`, `Hadamard_dislocation_bothstrands(
closure="arch")`, `S_rebit_dual(closure="arch")` and `inject_state`. Their
fault-tolerant settings per distance are built by `ft_model(d)` in
diagnostics/ft/cnot_ft.py, h_clearance.py and s_clearance.py. The other gate
methods (`CNOT`, `CNOT_compact`, `CNOT_compact_legacy`, `Hadamard`,
`Hadamard_full`, `Hadamard_global_halfcell`, `Hadamard_halfcell`, the
midline `Hadamard_dislocation` and `S_rebit`) are kept for regressions and
are not the paper's gates.
"""

import networkx as nx
from .gate_geometry import (
    _MBQC_Logical_CNOT,
    _MBQC_Logical_CNOT_compact,
    _MBQC_Logical_CNOT_compact_legacy,
    _MBQC_Logical_CNOT_ft,
    _MBQC_Logical_Hadamard,
    _MBQC_Logical_Pauli_on_qubit,
    _MBQC_arangement_of_qubits,
    _test_close_then_open_vertex_stabilizer,
    _test_close_then_open_vertex_stabilizer_with_dual_cycle,
    get_qubit_coordinates,
)


def _arch_h_tubes(x_t, ylo, yhi, z_c, fresh_sep=1, clear=0.5):
    """Arch-closure tubes of the both-strands Hadamard on a V pair at
    (x_t, ylo), (x_t, yhi) cut at z_c: the arch legs and closing bridge,
    the linking fresh pair and its walk-back. The converting tubes and the
    home columns are not included. Shared by
    `Hadamard_dislocation_bothstrands(closure="arch")` and, shifted by
    -(1/2, 1/2, 1/2), by the dual rebit S (`S_rebit_dual(closure="arch")`)."""
    extra = int(clear - 0.5)
    z_move = z_c + 3 + extra
    ymid = ylo + 1 + extra
    assert ymid - (ylo + 0.5) >= clear and (yhi + 0.5) - ymid >= clear, (
        "the creation bridge needs clear from both arch legs: dy >= 2 clear")
    # fresh_sep g: the linking fresh pair opens g cells apart.  g = 1
    # reproduces the stim-verified template.  There the pair's Zbar
    # string has length 1 until it walks home, so the gate has
    # distance 1 (verification/test_cube_checks.py).  Braiding
    # needs same-type defects at least the code distance apart
    # (Raussendorf-Harrington-Goyal 2007), hence g = min(s_intra, 4).
    # A walks south then east, B north then west; they stay >= g apart.
    a = fresh_sep // 2                   # = ceil((g-1)/2)
    b = (fresh_sep - 1) // 2             # = floor((g-1)/2)
    xa, xb = x_t - a, x_t + 1 + b
    assert min(a, b) + 0.5 >= clear, "the fresh columns need clear from the arch plane"
    tubes = [
        (x_t + 0.5, ylo + 0.5, z_c + 1, z_c + 2),    # leg up (lower)
        (x_t + 0.5, yhi + 0.5, z_c + 1, z_c + 2),    # leg up (upper)
        (xa, ymid, z_c + 1, z_move),                 # fresh A (west)
        (xb, ymid, z_c + 1, z_move),                 # fresh B (east)
    ]
    tubes += [(x_ + 0.5, ymid, z_c + 1, z_c + 1)     # creation bridge
              for x_ in range(int(xa), int(xb))]     #   (pierces loop)
    tubes += [(xa, y_ + 0.5, z_move, z_move)         # slide A south
              for y_ in range(int(ylo), int(ymid))]
    tubes += [(x_ + 0.5, ylo, z_move, z_move)        # slide A east
              for x_ in range(int(xa), int(x_t))]
    tubes += [(x_ + 0.5, yhi, z_move, z_move)        # slide B west
              for x_ in range(int(x_t), int(xb))]
    tubes += [(x_t + 0.5, y_, z_c + 2.5, z_c + 2.5)  # closing bridge
              for y_ in range(int(ylo) + 1, int(yhi) + 1)]
    tubes += [(xb, y_ + 0.5, z_move, z_move)         # slide B north
              for y_ in range(int(ymid), int(yhi))]
    return tubes


class MBQC_3D_cluster_state:
    def __init__(self, s1:int, s2:int, N:int, physical_pauli_chain:bool=False):
        """
        self.gate is of the form: ("gate_name(X/Z)", (list of operated qubits (x, y, layer) ))
        self.left_out_stabilizers is of the form: (x,y,layer)

        Parameters
        ----------
        physical_pauli_chain : bool, default False
            If True, X̄ and Z̄ logical Pauli's are implemented as a chain of
            physical Pauli gates on cluster qubits (Section IV.B.2's
            chain-implementation of physical-support compilation). If
            False, X̄ and Z̄ are frame-tracked: the cluster physics is
            unchanged and the gate effect is applied via an offline
            marker XOR in run_error_corrected. Frame-tracking is the
            default because it composes correctly with CNOT and
            Hadamard. The chain implementation interacts with the
            topology of multi-qubit gate braids and makes, for example,
            X̄_c;CNOT order-sensitive.
        """
        self.s1 = s1
        self.s2 = s2
        self.N = N
        self.physical_pauli_chain = physical_pauli_chain
        self.qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
        self.layer = 0
        self.gate = []
        self.discarded_qubits = []
        self.distorted_layers = []
        self.unusual_connections = []
        self.qubit_basis = ["V"] * N   # per-qubit encoding: "V"=primal, "F"=dual
        self.left_out_stabilizers = []
        self.distorted_layer = []
        # Per-qubit V<->F encoding transitions: qubit_id -> list of
        # (transition_z, new_basis). Populated by Hadamard. Consumed by
        # _encoding_at() so the correlation-surface constraint loop knows the
        # encoding AT EACH z-layer (the V->F flip happens partway through the
        # circuit, not at the gate's end layer).
        self._encoding_transitions = {i: [] for i in range(N)}
        # Raw defect-coordinate channels for defect patterns that are not
        # expressible as routed stab points (the Hadamard_full overlap-slab
        # bridges + uncheck ladders). Consumed by get_defect_tubes_primal /
        # get_defect_tubes_dual. Empty by default -> exact no-op for every
        # validated gate.
        self._extra_primal_defects = []
        self._extra_dual_defects = []

        stabs = []
        for i, (x, y) in self.qubits_index_coordinates:
            stabs.append((x, y, 0, self.qubit_basis[i]))
        self._add_left_out_stabilizers(stabs)

    def _add_left_out_stabilizers(self, stabs):
        # Terminal-gate guard: the half-cell Hadamards end the pattern at
        # the (stepped) readout surface — no further layers may be emitted.
        # Every logical gate routes its defect layers through here, so a
        # gate applied after a terminal one fails loudly instead of
        # silently building geometry that conflicts with _output_z and the
        # mesa trim.
        _term = getattr(self, "_terminal_gate", None)
        if _term is not None:
            raise RuntimeError(
                f"no gates may follow the terminal gate {_term!r}; the "
                "half-cell Hadamard is a readout-plane choice. For H "
                "followed by more computation use the dislocation "
                "Hadamard (Hadamard_dislocation_bothstrands).")
        if not hasattr(self, '_width_per_qubit'):
            self._width_per_qubit = self.s1 // self.N if self.N > 0 else 1
            
        for stab in stabs:
            x, y, layer, stype = stab[:4]
            q_id = None
            flag = None
            
            # Check for inheritance from adjacent stabilizers
            for old_stab in reversed(self.left_out_stabilizers):
                ox, oy, olayer, ostype, oq_id, oflag = old_stab
                if ostype == stype and max(abs(x - ox), abs(y - oy), abs(layer - olayer)) <= 1.5:
                    q_id = oq_id
                    flag = oflag
                    break
            # Need to change this for Hadamard gate! 
            if q_id is None and stype in ["V"]:
                # Fallback for completely new unattached holes
                q_id = int(x // self._width_per_qubit)
                q_id = max(0, min(q_id, self.N - 1))
                flag = "lower" if y < self.s2 / 2 else "upper"
                
            self.left_out_stabilizers.append((x, y, layer, stype, q_id, flag))

    
    def Id(self, qubits_id = 0):
        layer = self.layer
        stabs = []
        for i, (x, y) in self.qubits_index_coordinates:
            if self.qubit_basis[i] == "F":
                stabs.append((x - 0.5, y - 0.5, layer, self.qubit_basis[i]))
            else:
                stabs.append((x, y, layer, self.qubit_basis[i]))
        self._add_left_out_stabilizers(stabs)
        self.gate.append(("Id", (qubits_id, layer)))
        self.layer += 1

    def Z(self, qubits_id = 0):
        layer = self.layer
        # Emit the physical chain payload only if the caller opted into
        # physical-support compilation. By default (frame-tracked) the
        # chain is skipped and the X̄/Z̄ logical is realized purely via
        # the offline marker XOR. This avoids the order-sensitive
        # interaction between physical Pauli chains and CNOT-braid
        # topology that breaks X̄_c;CNOT.
        if self.physical_pauli_chain:
            Z_operator_locations = _MBQC_Logical_Pauli_on_qubit(qubits_id, self.qubits_index_coordinates, gate="Z")
            Operate_on_physical_qubits = []
            for coord in Z_operator_locations:
                x1, y1, x2, y2 = coord
                Operate_on_physical_qubits.append( [(x1, y1, layer), (x2, y2, layer)] )
            self.gate.append(("Z", Operate_on_physical_qubits))
        # Log the logical Z̄ application with its qubit_id so
        # run_error_corrected can XOR a gate-induced expected-flip term
        # into the logical_error bit. The pipeline's surface readout
        # naturally responds to the physical Z chain on cluster qubits
        # via Pauli-frame propagation, but the formula
        # "error = out_parity ^ surf_parity ^ corr_parity" lacks a term
        # for the *expected* logical-Pauli action induced by the gate.
        # Without this record, every noiseless Z̄ shot reports error=1
        # because surf_parity flips while out_parity stays unchanged.
        self.gate.append(("Z_logical", (qubits_id, layer)))
        stabs = []
        for i, (x, y) in self.qubits_index_coordinates:
            if self.qubit_basis[i] == "F":
                stabs.append((x - 0.5, y - 0.5, layer, self.qubit_basis[i]))
            else:
                stabs.append((x, y, layer, self.qubit_basis[i]))
        self._add_left_out_stabilizers(stabs)
        self.layer += 1

    def X(self, qubits_id = 0):
        layer = self.layer
        # Chain payload only on request; see the comment in Z().
        if self.physical_pauli_chain:
            X_operator_locations = _MBQC_Logical_Pauli_on_qubit(qubits_id, self.qubits_index_coordinates, gate="X")
            Operate_on_physical_qubits = []
            for coord in X_operator_locations:
                x1, y1, x2, y2 = coord
                Operate_on_physical_qubits.append( [(x1, y1, layer), (x2, y2, layer)] )
            self.gate.append(("X", Operate_on_physical_qubits))
        # Symmetric to Z (see comment above): X̄ does not flip the
        # X-eigenvalue (X̄|+⟩=|+⟩), so the expected flip is 0 for an
        # X-basis output measurement. We log the qubit_id anyway so the
        # pipeline can consume the marker uniformly across X/Z/H gates.
        self.gate.append(("X_logical", (qubits_id, layer)))
        stabs = []
        for i, (x, y) in self.qubits_index_coordinates:
            if self.qubit_basis[i] == "F":
                stabs.append((x - 0.5, y - 0.5, layer, self.qubit_basis[i]))
            else:
                stabs.append((x, y, layer, self.qubit_basis[i]))
        self._add_left_out_stabilizers(stabs)
        self.layer += 1
    
    def CNOT(self, control_qubit_id = 0, target_qubit_id = 1):
        # Barrier round before the CNOT braid. ``Id`` itself iterates over
        # every logical qubit when emitting stabilizers, so passing
        # ``control_qubit_id`` here only affects the gate-log label (it
        # makes downstream traces clearer for CNOTs that don't involve
        # qubit 0).
        # Legacy braid, kept for regressions. The exact Choi-state test
        # (diagnostics/ft/choi.py) shows it is a measure-and-reprepare
        # channel, not a coherent CNOT. Valid only for X→X runs on X̄-basis
        # product inputs. The paper's CNOT is CNOT_ft.
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked_stabilizers_CNOT, new_layer = _MBQC_Logical_CNOT(self.s1, self.s2, self.N, control_qubit=control_qubit_id, target_qubit=target_qubit_id, init_layer=layer, qubit_basis=self.qubit_basis)
        self._add_left_out_stabilizers(unchecked_stabilizers_CNOT)
        self.layer = new_layer
        self.gate.append(("CNOT", (control_qubit_id, target_qubit_id, layer)))

    def CNOT_ft(self, control_qubit_id=0, target_qubit_id=1, delta=0.5, south_extra=1,
                width=None, cap="wall"):
        """The legacy braid with the dual loop `delta` cells clear of the
        primal holes (see _MBQC_Logical_CNOT_ft). delta=0.5 with cap="cone"
        is CNOT(). This is the paper's CNOT. With the per-distance settings
        of diagnostics/ft/cnot_ft.py (`ft_model(d)`) it is a both-sector
        coherent CNOT, checked at d = 6, 9 and 12."""
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked, new_layer = _MBQC_Logical_CNOT_ft(
            self.s1, self.s2, self.N, control_qubit=control_qubit_id,
            target_qubit=target_qubit_id, init_layer=layer,
            qubit_basis=self.qubit_basis, delta=delta, south_extra=south_extra,
            width=width, cap=cap)
        self._add_left_out_stabilizers(unchecked)
        self.layer = new_layer
        self.gate.append(("CNOT", (control_qubit_id, target_qubit_id, layer)))

    def CNOT_compact(self, control_qubit_id=0, target_qubit_id=1, d_t=3):
        """Compact 'ring-at-constant-z' CNOT braid (see
        _MBQC_Logical_CNOT_compact), using O(d_t) time slices instead of
        O(s2 + sep_x). It does NOT implement a CNOT. The single static
        ring leaves each correlation surface coupled only to its own
        input, so the gate acts as the identity. Kept only as a regression
        for that failure mode."""
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked_stabilizers_CNOT, new_layer = _MBQC_Logical_CNOT_compact(
            self.s1, self.s2, self.N,
            control_qubit=control_qubit_id,
            target_qubit=target_qubit_id,
            init_layer=layer,
            qubit_basis=self.qubit_basis,
            d_t=d_t,
        )
        self._add_left_out_stabilizers(unchecked_stabilizers_CNOT)
        self.layer = new_layer
        self.gate.append(("CNOT", (control_qubit_id, target_qubit_id, layer)))

    def CNOT_compact_legacy(self, control_qubit_id=0, target_qubit_id=1, rail_gap=1):
        """Compact CNOT: a compressed form of the legacy braid. It uses
        single-layer F-moves and a non-planar around-target loop, and fills
        the empty z-layers between the disjoint F-slabs with bridge
        F-cells, so the F-defect becomes one connected tube. Its X-sector
        footprint matches the legacy braid (X1 -> X0 X1) at d in
        {6, 9, 12}, at about 4-7x less wall-clock time. See
        _MBQC_Logical_CNOT_compact_legacy.

        Like `CNOT`, it is a measure-and-reprepare channel under the exact
        Choi-state test (diagnostics/ft/choi.py), not a coherent CNOT, and
        its control tubes have a two-layer gap. Kept for regressions. The
        paper's CNOT is `CNOT_ft`."""
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked, new_layer = _MBQC_Logical_CNOT_compact_legacy(
            self.s1, self.s2, self.N,
            control_qubit=control_qubit_id, target_qubit=target_qubit_id,
            init_layer=layer, qubit_basis=self.qubit_basis, rail_gap=rail_gap)
        self._add_left_out_stabilizers(unchecked)
        self.layer = new_layer
        self.gate.append(("CNOT", (control_qubit_id, target_qubit_id, layer)))

    def test_dual_works(self, control_qubit_id = 0):
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked_stabilizers, new_layer = _test_close_then_open_vertex_stabilizer_with_dual_cycle(self.s1, self.s2, self.N, control_qubit=control_qubit_id, init_layer=layer)
        self._add_left_out_stabilizers(unchecked_stabilizers)
        self.layer = new_layer
        self.gate.append(("test_dual_works", (control_qubit_id, layer)))

    def test_closing(self, control_qubit_id = 0):
        self.Id(control_qubit_id)
        layer = self.layer
        unchecked_stabilizers, new_layer = _test_close_then_open_vertex_stabilizer(self.s1, self.s2, self.N, control_qubit=control_qubit_id, init_layer=layer)
        self._add_left_out_stabilizers(unchecked_stabilizers)
        self.layer = new_layer
        self.gate.append(("test_closing", (control_qubit_id, layer)))

    def Hadamard(self, qubits_id=0):
        """Worldline V→F Hadamard, kept for regressions only. Do not use it
        as a logical H. The stabilizer-frame verifier
        (verification/hadamard_logical_verifier.py) shows that this hop is
        physically an X̄ measure-and-reprepare channel, not a coherent
        Hadamard. Z̄-eigenstate inputs come out X̄-stabilized, which an
        X→X fidelity of 1.000 cannot detect. The paper's Hadamard is
        `Hadamard_dislocation_bothstrands(closure="arch")`.

        Apply a logical Hadamard gate on qubit `qubits_id` via the
        3D lattice line-defect method (arXiv:2412.09781v3, §4.1).
        Flips the qubit's encoding between primal ("V") and dual ("F")."""
        layer = self.layer
        self.distorted_layers += [layer]
        # The V->F transition (the new sublattice's defect holes first appear)
        # happens one layer after the gate's init layer — see
        # _MBQC_Logical_Hadamard: the half-lattice shift opens the F-tube at
        # init_layer+1. Record it BEFORE `layer` is overwritten with the end
        # layer so _encoding_at() can report the per-z encoding correctly.
        transition_z = layer + 1
        new_basis = "F" if self.qubit_basis[qubits_id] == "V" else "V"
        unchecked_stabilizers, discarded_qubits, unusual_connections, layer = _MBQC_Logical_Hadamard(
            self.s1, self.s2, self.N,
            target_qubit=qubits_id, init_layer=layer)
        self._add_left_out_stabilizers(unchecked_stabilizers)
        self.layer = layer
        self.discarded_qubits += discarded_qubits
        self.unusual_connections += unusual_connections
        # Record the gate at its TRANSITION layer (not the end layer): the
        # gate-log layer is read by build_3d_circuit._encoding_at_z as the
        # V<->F flip point, so it must be where the encoding actually changes.
        self.gate.append(("Hadamard", (qubits_id, transition_z)))
        self._encoding_transitions.setdefault(qubits_id, []).append(
            (transition_z, new_basis))
        # Flip the qubit's encoding: primal ↔ dual
        self.qubit_basis[qubits_id] = new_basis

    def Hadamard_full(self, qubits_id=0):
        """Physically an X̄ measure-and-reprepare channel, NOT a coherent H
        (see the caveat below). Kept only for X→X-pipeline regressions.
        The paper's Hadamard is
        `Hadamard_dislocation_bothstrands(closure="arch")`.

        Logical Hadamard via a chained V→F→V code deformation
        (Tournaire et al. arXiv:2412.09781v3 §4.1).

        Two back-to-back half-lattice-shift transition slabs separated by a
        short F-tube body, occupying six consecutive z-layers and returning
        the qubit to its input V-encoding at the output:

          z0      : V-tube + F-tube run side by side (slab entry).
          z0 + 1  : V→F overlap layer — the V-tube bridge between the two
                    hole columns plus V uncheck ladders (columns cx±1) is
                    co-located with the F-tube bridge plus F uncheck
                    ladders on the half-shifted dual columns; this caps the
                    V-tube and opens the F-tube via the half-lattice shift
                    (−½,−½,+½). Encoding flips V→F at z0+2.
          z0 + 2  : F-tube body (dual punctures at (cx−½, y_h−½)).
          z0 + 3  : slab-2 entry (both tubes).
          z0 + 4  : F→V overlap layer — mirror of z0+1 with the shift
                    reversed (+½,+½), closing the F-tube and reopening the
                    V-tube at the original columns. Encoding flips F→V at
                    z0+5.
          z0 + 5  : V-tube resumes; the gate ends V-encoded.

        This mirrors the `FixedCNOTModel.Hadamard`
        (physical_hadamard='full') defect pattern in this model's
        left-out-stabilizer + raw-defect-coordinate language, so the gate
        composes with this model's Id/X/Z/CNOT in the X→X pipeline, and
        the encoded Hadamard's X↔Z action is carried by the classical
        frame convention (Knill 2005; Fowler et al. 2012; Litinski 2019).

        Physical-channel caveat (verification/hadamard_logical_verifier.py).
        At the cluster level this construction, and the FixedCNOTModel
        original it mirrors, is NOT a coherent identity or Hadamard.
        Capping one tube and reopening the other implements a destructive
        logical X̄ measure-and-reprepare channel. The output is an X̄
        eigenstate for every input (Z̄-eigenstate inputs come out
        X̄-stabilized). The X→X p=0 pipeline benchmark cannot detect this,
        because an X̄ measure-reprep channel passes X→X with fidelity
        1.000. It is safe only when the logical register is in an X̄-basis
        product state at the slab, as in the X→X sweeps."""
        q = qubits_id
        if not (0 <= q < self.N):
            raise ValueError(f"qubit id {q} out of range")
        z0 = self.layer
        cx, cy1 = None, None
        for idx, (x, y) in self.qubits_index_coordinates:
            if idx == q:
                cx, cy1 = x, y
                break
        cy1 = self.s2 // 3
        cy2 = 2 * self.s2 // 3
        fx, fy1, fy2 = cx - 0.5, cy1 - 0.5, cy2 - 0.5

        def emit_layer(z, tube):
            """Extend qubit q's defect tube at layer z on sublattice
            `tube` ("V" or "F"), plus every other qubit's tube in its own
            encoding. The tubes SWITCH across the slabs (V-tube only while
            V-encoded, F-tube only while F-encoded) — running both tubes
            side-by-side with the overlap rungs turns the gate into a
            destructive Zbar measure-and-reprep channel (established with
            hadamard_logical_verifier.py)."""
            stabs = []
            for i, (x, y) in self.qubits_index_coordinates:
                if i == q:
                    continue
                if self.qubit_basis[i] == "F":
                    stabs.append((x - 0.5, y - 0.5, z, "F"))
                else:
                    stabs.append((x, y, z, "V"))
            if tube == "V":
                stabs.append((cx, cy1, z, "V"))
                stabs.append((cx, cy2, z, "V"))
            else:
                stabs.append((fx, fy1, z, "F"))
                stabs.append((fx, fy2, z, "F"))
            self._add_left_out_stabilizers(stabs)

        def emit_overlap(z):
            """Overlap layer: co-located V and F bridges + uncheck ladders
            (the half-lattice-shift identification of the two codes)."""
            # V-tube bridge between the holes + uncheck ladders at cx±1
            # (primal y-link midpoints, raw coordinates).
            for x_col in (cx - 1.0, cx, cx + 1.0):
                if not (0.0 <= x_col <= float(self.s1)):
                    continue
                y_mid = cy1 + 0.5
                while y_mid < cy2:
                    self._extra_primal_defects.append(
                        (float(x_col), y_mid, float(z)))
                    y_mid += 1.0
            # F-tube bridge + uncheck ladders on the half-shifted dual
            # columns (dual y-link midpoints at z+0.5).
            for x_col in (fx - 1.0, fx, fx + 1.0):
                if not (-0.5 <= x_col <= float(self.s1) + 0.5):
                    continue
                for y_int in range(cy1, cy2):
                    self._extra_dual_defects.append(
                        (float(x_col), float(y_int), float(z) + 0.5))

        # ── Slab 1: V → F ────────────────────────────────────────────────
        emit_layer(z0, "V")
        emit_layer(z0 + 1, "V")
        emit_overlap(z0 + 1)
        self._encoding_transitions.setdefault(q, []).append((z0 + 2, "F"))
        self.qubit_basis[q] = "F"
        emit_layer(z0 + 2, "F")

        # ── Slab 2: F → V (mirror) ───────────────────────────────────────
        emit_layer(z0 + 3, "F")
        emit_layer(z0 + 4, "F")
        emit_overlap(z0 + 4)
        self._encoding_transitions.setdefault(q, []).append((z0 + 5, "V"))
        self.qubit_basis[q] = "V"
        emit_layer(z0 + 5, "V")

        self.gate.append(("Hadamard_full", (q, z0)))
        self.layer = z0 + 6

    def Hadamard_global_halfcell(self):
        """A physically valid coherent Hadamard, but a readout-plane
        extension rather than a defect-based gate, and TERMINAL and GLOBAL
        only. Kept for regressions (verification/_dbg_io_matrix.py cases
        8-9). It is not the paper's Hadamard, which is
        `Hadamard_dislocation_bothstrands(closure="arch")`.

        TERMINAL global logical Hadamard via the paper's §4.1.1
        half-unit-cell extension (arXiv:2412.09781v3: "extending the
        measurement pattern by half a unit cell corresponds to carrying
        out one global Hadamard").

        Mechanism: the foliated cluster advances the encoded code by an
        H-conjugation every half z-step, so terminating the pattern on the
        DUAL plane at z = layer + 1/2 (instead of the primal plane at
        z = layer) reads the H-conjugated code. Each V-tube is extended
        one extra defect layer so its holes puncture the dual plane, where
        they act as plaquette holes of the dual-plane code — the logical
        X̄/Z̄ roles swap at the same (x, y) support.

        Verified coherent at p=0 with hadamard_logical_verifier.py
        ("halfcell"/"halfcellz"): X̄-eigenstate input → Z̄_D-stabilized
        output AND Z̄-eigenstate input → X̄_D-stabilized output (the
        two-axis signature only a unitary H·Pauli can produce; every
        worldline V→F construction tested instead collapses to an
        X̄- or Z̄-measure-and-reprep channel).

        Constraints:
          - GLOBAL: applies H to ALL N encoded qubits at once (§4.1.1;
            making it per-qubit needs the §4.1.2 dislocation).
          - TERMINAL: must be the last gate before readout. The readout
            plane moves to z = layer + 1/2 (`_output_z`), and the readout
            operators are the dual-plane ("D") ones: X̄_D = X-string at the
            logical_Z 2D support, Z̄_D = Z-loop at the logical_X support,
            both unshifted, on the z = layer + 1/2 plane.
          - All qubits must be V-encoded when it is applied.

        The gate decodes through run_error_corrected with the conjugate
        output basis (X→Z and Z→X).
        """
        assert all(b == "V" for b in self.qubit_basis), (
            "Hadamard_global_halfcell requires every qubit V-encoded")
        L = self.layer
        stabs = []
        for i, (x, y) in self.qubits_index_coordinates:
            stabs.append((x, y, L, "V"))
        self._add_left_out_stabilizers(stabs)
        self._half_cell_extension = True
        self._output_z = L + 0.5
        self.gate.append(("Hadamard_global_halfcell", (L,)))
        self._terminal_gate = "Hadamard_global_halfcell"
        # self.layer stays at L: the cell generator builds from s3=L and
        # the half-cell window extension adds the dual output plane.

    def Hadamard_halfcell(self, qubits_id=0, margin=2):
        """A physically valid coherent per-qubit Hadamard, but a
        readout-plane choice (no defect manipulation), TERMINAL only and
        for an edge qubit only. Kept for regressions
        (verification/_dbg_io_matrix.py case 10). It is not the paper's
        Hadamard, which is `Hadamard_dislocation_bothstrands(closure="arch")`.

        TERMINAL logical Hadamard on ONE logical qubit via a REGIONAL
        half-cell extension (a 'mesa' reading of paper §4.1.2).

        Mechanism: identical physics to `Hadamard_global_halfcell`, but the
        lattice window is raised by half a unit cell only over a slab
        region R in x containing the target's defect columns. The readout
        surface is STEPPED: the dual plane at z = layer + 1/2 inside R
        (target read with role-swapped, unshifted "D" operators = its
        H-image) and the ordinary primal plane at z = layer outside R
        (spectators read with their usual V operators = identity on them).
        There is no node displacement, seam rewiring or tube transition.
        The only lattice feature is the step edge, which is transparent.
        The gate is verified coherent on both axes at p=0 for wall
        placements on either side of a dual column. Constructions that
        instead move nodes or hop the tube to the other sublattice are
        measure-reprep channels.

        Constraints:
          - TERMINAL: must be the last gate before readout.
          - The target must be V-encoded.
          - The slab is one-sided: the target must be the leftmost or
            rightmost qubit (a middle qubit needs a two-walled slab,
            untested). `margin` = wall distance in cells from the
            target's column.
        """
        q = qubits_id
        if not (0 <= q < self.N):
            raise ValueError(f"qubit id {q} out of range")
        assert self.qubit_basis[q] == "V", (
            "Hadamard_halfcell target must be V-encoded")
        L = self.layer
        cx = None
        anchors = []
        others_x = []
        for i, (x, y) in self.qubits_index_coordinates:
            if i == q:
                cx = x
                anchors.append((x, y))
            else:
                others_x.append(x)
        if all(ox > cx for ox in others_x) or not others_x:
            region = (-1.0, cx + margin + 0.25)
        elif all(ox < cx for ox in others_x):
            region = (cx - margin - 0.25, float(self.s1) + 1.0)
        else:
            raise NotImplementedError(
                "Hadamard_halfcell: target must be the leftmost or "
                "rightmost qubit (two-walled slab untested)")
        assert not any(region[0] <= ox <= region[1] for ox in others_x), (
            "half-cell region would enclose another qubit; reduce margin")
        # Extend ONLY the target's tubes one defect layer so its holes
        # puncture the mesa's dual plane (plaquette holes there).
        self._add_left_out_stabilizers(
            [(x, y, L, "V") for (x, y) in anchors])
        self._half_cell_extension = True     # builder window -> L + 0.5
        self._half_cell_region = region      # builder trims outside R
        self._output_z = [L, L + 0.5]        # stepped readout surface
        halfq = getattr(self, "_halfcell_qubits", None)
        if halfq is None:
            halfq = set()
        halfq.add(q)
        self._halfcell_qubits = halfq        # per-qubit "D" readout flag
        self.gate.append(("Hadamard_halfcell", (q, L)))
        self._terminal_gate = "Hadamard_halfcell"
        # self.layer stays at L (terminal, like the global half-cell H).

    def Hadamard_dislocation(self, qubits_id=0):
        """MID-CIRCUIT (non-terminal) logical Hadamard on ONE qubit via
        the §4.1.2 dislocation + Fig-6 braid-back, midline template.

        Status. This midline template is kept for regressions and is not
        the paper's Hadamard, which is
        `Hadamard_dislocation_bothstrands(closure="arch")`. It is still
        the only dislocation Hadamard that supports N = 2 slab-bounded
        registers, and `S_rebit` uses its geometry internally.

        Mechanism (all stim-verified): an hcut dislocation displaces the
        upper half-lattice (bounded to an x-slab around the target when
        N > 1) by the body diagonal; the target's lower tube crosses the
        seamless slit W and converts (plaquette-in-frame), the upper tube
        crosses the distorted wedge (site-in-frame); the converted line
        U-turns as an F-arc annihilating ON the core line, threaded once
        by a freshly opened V-pair that inherits the qubit H-CONJUGATED:
        Xbar_in -> Zbar(fresh), Zbar_in -> Xbar(fresh). The lattice above
        the cut is a normal RHG lattice in the displaced frame
        (frame-integer coords = pre coords), so computation continues.

        Effects on the model (walk-back). The fresh pair opens at
        (x_t+1, .) to LINK the arc. It is then TRANSPORTED back above the
        arc, so the qubit RETURNS to its original columns (x_t, y1),
        (x_t, y2) and `qubits_index_coordinates` is unchanged. `layer`
        advances by 4 (one extra layer for the home continuation above the
        transport). `_dislocation` records everything the graph builder
        needs. The gate flips the target's effective I/O basis (H). Because
        the qubit is home, readout is a STANDARD pair on the displaced
        output plane (no dressing).

        Pipeline. The gate decodes end-to-end through run_error_corrected,
        both axes. Outputs are on the displaced pre-s3 plane. An X input
        reads the target's Z̄ chain between the HOME holes (output basis
        "Z"). A Z input reads the target's X̄ star at the HOME lower hole
        (output basis "X"), with the braid-back teleport's fixed −1 on X̄
        folded in build_3d_circuit. Requires z_c >= 2 (asserted below).
        In an N = 2 slab, X->Z with spectators decodes. The slab Z->X
        readout is a known limitation: its image routes through the
        lateral wedge and the surface solve fails honestly. Noisy decoding
        above the cut uses the pre-frame cube enumeration.
        """
        assert self.qubit_basis[qubits_id] == "V", (
            "Hadamard_dislocation requires the target V-encoded")
        # STACKED second dislocation-H: H;H = Id is supported by stacking a
        # second cut in the first cut's displaced frame (the lattice
        # builder's `stack2` mechanism). The WALKED-BACK stacked composition (gate-2 = same template shifted +4 in z, same x,
        # since the walk-back returns the qubit home) is stim-verified
        # coherent IDENTITY at d in {6, 9}: X̄_in -> pure-X image, Z̄_in ->
        # pure-Z image at the doubly-displaced home pair. Composition rules:
        # gate-1's open-ended home tube is CAPPED at gate-2's cut (it becomes
        # gate-2's converting segment) and gate-2's own converting tube is
        # DROPPED (the column below its cut is gate-1's braid, not a bare
        # worldline). Readout: even gate count = standard home-pair readout,
        # NO basis flip, NO X̄ dress/−1 (parity-gated in circuit_builder /
        # pipeline via n_gates).
        _prev = getattr(self, "_dislocation", None)
        if _prev is not None:
            assert _prev["target"] == qubits_id, (
                "stacked dislocation-H must target the same qubit")
            assert _prev.get("stack2_yz") is None, (
                "at most two stacked dislocations per model supported so far")
        # Decoder constraint: the fully-constrained correlation-surface
        # solve needs one clean memory layer between the input plane and
        # the cut (z_c >= 2, the stim-verified geometry). At z_c = 1 the
        # Z->X readout solve fails and only an input-anchored fallback
        # remains, which is insoluble there.
        assert self.layer >= 2, (
            "Hadamard_dislocation needs z_c >= 2: apply at least two Id "
            "layers (or other gates) before the dislocation")
        L = self.layer
        coords = [c for i, c in self.qubits_index_coordinates
                  if i == qubits_id]
        (x1, y1), (x2, y2) = coords
        assert x1 == x2 and abs(y2 - y1) >= 2, (
            "template needs the standard pair layout: same x, dy >= 2")
        x_t, ylo, yhi = x1, min(y1, y2), max(y1, y2)
        y_L = (ylo + yhi) // 2
        z_c = L
        # Stim-verified puncture template, offset to (x_t, z_c): the
        # converting lower line becomes an F-arc annihilating on the core,
        # and a wide fresh pair at x_t + 1 threads it. Any dy >= 2 works
        # (d-scaling: dy = 2*s2//3 - s2//3). The arc and core jog are
        # anchored at the LOWER hole row and the midline y_L, both
        # parametric. The fresh pair opens as a connected U via bridges
        # spanning EVERY half-integer y between the holes at its creation
        # layer (for dy=2 these are the two template bridges).
        # WALK-BACK: the Fig-6 braid-back is completed so the qubit RETURNS
        # to its original columns (x_t, ylo)/(x_t, yhi). The fresh pair MUST
        # open at x_t+1 to LINK the F-arc (arc at x in [x_t+.5, x_t+1.5], z
        # in [z_c+.5, z_c+2.5]). At x_t it would not link (stim:
        # identity-class). So it opens at x_t+1, the link forms, and both
        # holes SLIDE one cell west at z_move = z_c+3. This is strictly
        # ABOVE the arc, so the transport never re-crosses it (re-crossing
        # would unlink and give H.H = I). The fresh-UPPER hole merges into
        # the material partner column at (x_t, yhi). The fresh-LOWER hole
        # continues home at (x_t, ylo). Smooth defect transport is a logical
        # identity, so the H is preserved and the readout is a STANDARD
        # home-column pair. Stim verification puts the output logical on
        # the home columns.
        z_move = z_c + 3
        tubes = [
            (x_t, ylo, 0, z_c),                                  # V below (converts)
            (x_t + 0.5, ylo + 0.5, z_c + 1, z_c + 2),            # arc up
            (x_t + 1, ylo + 0.5, z_c + 2.5, z_c + 2.5),          # arc bridge
            (x_t + 1.5, ylo + 0.5, z_c + 1, z_c + 2),            # arc down
            (x_t + 1, ylo, z_c + 1, z_move),                     # fresh-lower (links)
            (x_t + 1, yhi, z_c + 1, z_move),                     # fresh-upper (links)
            (x_t + 0.5, ylo, z_move, z_move),                    # slide lower -> home
            (x_t + 0.5, yhi, z_move, z_move),                    # slide upper -> partner
            (x_t, ylo, z_move, None),                            # home lower column -> top
            # (x_t, yhi) home upper column is the material partner (full height)
        ]
        # Core jog: the descending F-leg must ANNIHILATE ON THE CORE line at
        # y ~ y_L. For dy in {2,3} the midline is adjacent to the arc row
        # (single verified jog point); for wider pairs the jog is the PATH
        # (x_t+1.5, ylo+1 .. y_L) at z_c+0.5. A single detached point
        # would leave the arc capped mid-bulk, which stim shows is the
        # DECOHERED mode (visible at d=12).
        tubes += [(x_t + 1.5, y_, z_c + 0.5, z_c + 0.5)
                  for y_ in range(int(ylo) + 1, int(y_L) + 1)]
        tubes += [(x_t + 1, y_ + 0.5, z_c + 1, z_c + 1)          # fresh U
                  for y_ in range(int(ylo), int(yhi))]           # bridges (base)
        if _prev is None:
            self._dislocation = {
                "y_L": y_L, "z_c": z_c, "w": 1, "z_move": z_move,
                "x_slab": (x_t - 2, x_t + 3) if self.N > 1 else None,
                "target": qubits_id, "tubes": tubes,
                "partner_full": (x_t, yhi),  # material partner line (home upper)
                "n_gates": 1,
            }
        else:
            # Second stacked gate: merge per the stim-verified composition
            # (see the stacking note above). z_c here is gate-2's cut.
            t1 = [(cx, cy, zlo, (z_c if zhi is None else zhi))
                  for (cx, cy, zlo, zhi) in _prev["tubes"]]     # cap at cut-2
            t2 = [t for t in tubes
                  if not (t[0] == x_t and t[1] == ylo and t[2] == 0)]
            self._dislocation = {
                **_prev, "tubes": t1 + t2, "z_move": z_move, "n_gates": 2,
                # gate-2 cut parameters, in the first cut's displaced frame
                # (frame-integer == pre coords above cut 1; rhg_graph converts
                # to the builder's frame-POSITION convention, value - 1/2).
                "stack2_yz": (y_L, z_c),
            }
        # NO retarget: the walk-back returns the qubit to its original columns
        # (x_t, ylo)/(x_t, yhi), so `qubits_index_coordinates` is unchanged.
        self.gate.append(("Hadamard_dislocation", (qubits_id, L)))
        for _ in range(4):     # z_c+1 open .. z_move slide .. +1 home layer
            self.layer += 1

    def Hadamard_dislocation_bothstrands(self, qubits_id=0, closure="core", fresh_sep=1,
                                         core_gap=1, clear=0.5):
        """Mid-circuit logical Hadamard via dislocation, BOTH-STRANDS
        variant. With closure="arch" and the per-distance settings of
        diagnostics/ft/h_clearance.py (`ft_model(d)`) this is the paper's
        Hadamard. The default closure="core" is the original stim-verified
        template and is kept for regressions.

        Checks. The template is stim-verified by
        verification/_dbg_hbothstrands_walkback.py at d∈{6,9}. The gate
        decodes end-to-end through run_error_corrected, checked by
        verification/_dbg_hbothstrands_pipeline.py (p=0 X→Z and Z→X det0
        at z_c∈{2,3}, non-terminal depth, d∈{6,9}, honesty coins, and a
        capped-jog control that fails honestly). The braid-back sign is +1
        because the upper strand's annihilation cancels the arc's −1, so
        pipeline.py applies the midline template's −1 fold only to the
        midline variant.

        Same hcut dislocation and braid-back teleport as
        `Hadamard_dislocation`, but the core is placed BEYOND both holes
        (y_L = yhi + 1) instead of at the midline, so BOTH defect tubes
        cross the seamless slit W and convert to dual lines (the qubit is
        momentarily fully dual-encoded = H in the relabelled frame). Both
        converted lines then annihilate ON the core, the lower via the
        midline template's F-arc + jog path and the upper via a short
        hook. The freshly opened V-pair that LINKS the arc once inherits
        the state H-conjugated (the mixed-braid CNOT one-bit teleport) and
        slides back to the home columns exactly as in the midline
        template. This is the explicit "convert both strands, then
        teleport back through a linked fresh pair" formulation.

        Readout, layer count (+4) and home-column return are identical to
        `Hadamard_dislocation`, but the braid-back sign is +1 rather than
        −1 (no X̄-readout fold). The only structural difference downstream
        is that the upper home column is an explicit tube above z_move
        rather than a full-height material partner (rhg_graph gates the
        partner append on the variant flag).

        Limitation: N == 1 only.

        Stacking. H·H = Id is supported (two calls per model, same
        closure). Gate-1's two home columns are capped at gate-2's cut
        (they become its converting segments) and gate-2's own converting
        tubes are dropped. This is the same `stack2` lattice mechanism as
        the midline template. The stack is stim-verified coherent IDENTITY
        at d∈{6,9} for both closures, and the gate-2-capped control
        DECOHERES (verification/_dbg_hbothstrands_stack.py). The pipeline
        gives p=0 det0 X→X and Z→Z with honesty coins and a reprep-chain
        control (verification/_dbg_hbothstrands_hh_pipeline.py). The net
        byproduct sign is +1, since each gate's braid-back is +1, unlike
        the midline's Ȳ-class net fold. pipeline.py gates the n_gates==2
        fold on the variant flag. Sweep worker: sweeps/hbs_arch_worker.py.

        closure="core" (default): both converted lines annihilate ON the
        core (arc + jog path / hook), and the fresh pair is the
        y-separated pair at x_t+1. closure="arch" (the paper's form): the
        two converted lines are CLOSED INTO EACH OTHER by a bulk F-arch (pair annihilation — never references the core's
        position); the closed loop lies in the x = x_t+1/2 plane, so the
        linking fresh pair is X-SEPARATED at (x_t, ymid)/(x_t+1, ymid),
        ymid = ylo+1, and walks back home in two stages ABOVE the arch
        (A: one step south to (x_t, ylo); B: north along x_t+1 to yhi,
        then one step west). Transports above the arch top never re-cross
        the loop, the same rule as the midline walk-back.
        """
        assert self.qubit_basis[qubits_id] == "V", (
            "Hadamard_dislocation_bothstrands requires the target V-encoded")
        # STACKED second bothstrands-H: H;H = Id via the same
        # `stack2` lattice mechanism as the midline template (a second cut in
        # the first cut's displaced frame). Composition rules, mirroring the
        # midline merge: gate-1's TWO open-ended home columns are CAPPED at
        # gate-2's cut (they become gate-2's two converting segments — the
        # bothstrands template's natural input), and gate-2's own two
        # converting tubes are DROPPED (the columns below its cut are gate-1's
        # braid, not bare worldlines). Walk-back returns the qubit home after
        # each gate, so gate-2 is the same template shifted +4 in z. Readout:
        # even gate count = standard home-pair readout, no basis flip; the
        # net braid-back byproduct sign is +1, checked at p=0 by
        # verification/_dbg_hbothstrands_hh_pipeline.py. Each bothstrands
        # gate is +1, unlike the midline's −1, so pipeline.py gates the
        # stacked Ȳ fold on the variant flag.
        _prev = getattr(self, "_dislocation", None)
        if _prev is not None:
            assert _prev["target"] == qubits_id, (
                "stacked bothstrands H·H must target the same qubit")
            assert _prev.get("stack2_yz") is None, (
                "at most two stacked dislocations per model supported so far")
            assert (_prev.get("variant") == "bothstrands"
                    and _prev.get("closure") == closure), (
                "stacked bothstrands H·H must reuse the same variant/closure "
                "template (mixing with the midline gate is unverified)")
        assert self.N == 1, (
            "bothstrands variant: N == 1 only for now (the wider cut with "
            "spectator slabs is unverified)")
        assert self.layer >= 2, (
            "Hadamard_dislocation_bothstrands needs z_c >= 2: apply at "
            "least two Id layers (or other gates) before the dislocation")
        L = self.layer
        coords = [c for i, c in self.qubits_index_coordinates
                  if i == qubits_id]
        (x1, y1), (x2, y2) = coords
        assert x1 == x2 and abs(y2 - y1) >= 2, (
            "template needs the standard pair layout: same x, dy >= 2")
        assert closure in ("core", "arch")
        x_t, ylo, yhi = x1, min(y1, y2), max(y1, y2)
        # core BEYOND both holes.  core_gap is the distance from the upper
        # hole to the dislocation line; 2412.09781 Sec. 4.1.2 needs the
        # defect lines to stay away from it.  core_gap = 1 reproduces the
        # stim-verified template.
        y_L = yhi + core_gap
        z_c = L
        # clear (arch only): the clearance between the dual arch and every
        # primal feature that is not its own converted tube. A primal chain
        # from a hole around the arch and back has length 2 clear + 2, so
        # distance 4 needs clear = 3/2 (Raussendorf-Harrington-Goyal 2007
        # Sec. 6, as for CNOT_ft). clear = 1/2 reproduces the stim-verified
        # template.
        assert clear == 0.5 or closure == "arch", "clear > 1/2 is arch only"
        extra = int(clear - 0.5)
        z_move = z_c + 3 + extra
        tubes = [
            (x_t, ylo, 0, z_c),                          # V lower (converts)
            (x_t, yhi, 0, z_c),                          # V upper (converts)
            (x_t, ylo, z_move, None),                    # home lower column
            (x_t, yhi, z_move, None),                    # home upper column
        ]
        if closure == "core":
            tubes += [
                (x_t + 0.5, ylo + 0.5, z_c + 1, z_c + 2),    # arc up
                (x_t + 1, ylo + 0.5, z_c + 2.5, z_c + 2.5),  # arc bridge
                (x_t + 1.5, ylo + 0.5, z_c + 1, z_c + 2),    # arc down
                (x_t + 0.5, yhi + 0.5, z_c + 1, z_c + 1),    # upper hook
                (x_t + 0.5, y_L, z_c + 0.5, z_c + 0.5),      # hook -> core
                (x_t + 1, ylo, z_c + 1, z_move),             # fresh-lower
                (x_t + 1, yhi, z_c + 1, z_move),             # fresh-upper
                (x_t + 0.5, ylo, z_move, z_move),            # slide -> home
                (x_t + 0.5, yhi, z_move, z_move),            # slide -> home
            ]
            # arc annihilates ON the core: jog PATH from the arc row to y_L
            # (same rule as the midline template; y_L is just further away)
            tubes += [(x_t + 1.5, y_, z_c + 0.5, z_c + 0.5)
                      for y_ in range(int(ylo) + 1, int(y_L) + 1)]
            tubes += [(x_t + 1, y_ + 0.5, z_c + 1, z_c + 1)  # fresh U bridges
                      for y_ in range(int(ylo), int(yhi))]
        else:
            # ARCH closure: the two converted lines rise and are CLOSED INTO
            # EACH OTHER by a bulk F-bridge (pair annihilation; the core is
            # never touched). The closed loop lies in the x = x_t+1/2 plane,
            # so the linking fresh pair is X-SEPARATED at ymid = ylo+1 with
            # its creation bridge piercing the loop once at z_c+1; the
            # two-stage walk-back happens at z_move, strictly ABOVE the arch
            # top (z_c+2.5), so the transports never re-cross the loop.
            tubes += _arch_h_tubes(x_t, ylo, yhi, z_c, fresh_sep, clear)
        if _prev is None:
            self._dislocation = {
                "y_L": y_L, "z_c": z_c, "w": 1, "z_move": z_move,
                "x_slab": None,
                "target": qubits_id, "tubes": tubes,
                # home-upper column coords: kept for the readout dressing-node
                # convention; NOT appended as a full-height material column
                # (gated in rhg_graph on the variant flag).
                "partner_full": (x_t, yhi),
                "n_gates": 1,
                "variant": "bothstrands",
                "closure": closure,
            }
        else:
            # Second stacked gate: cap gate-1's two open home columns at
            # gate-2's cut (they become its converting segments) and drop
            # gate-2's own converting tubes (zlo == 0). z_c here is gate-2's
            # cut, in the first cut's displaced frame (frame-integer == pre
            # coords above cut 1; rhg_graph converts to the builder's
            # frame-POSITION convention, value - 1/2).
            t1 = [(cx, cy, zlo, (z_c if zhi is None else zhi))
                  for (cx, cy, zlo, zhi) in _prev["tubes"]]
            t2 = [t for t in tubes
                  if not (t[0] == x_t and t[1] in (ylo, yhi) and t[2] == 0)]
            self._dislocation = {
                **_prev, "tubes": t1 + t2, "z_move": z_move, "n_gates": 2,
                "stack2_yz": (y_L, z_c),
            }
        self.gate.append(("Hadamard_dislocation_bothstrands", (qubits_id, L)))
        for _ in range(4 + extra):
            self.layer += 1

    def inject_state(self, qubits_id=0, basis="A"):
        """STATE INJECTION into logical qubit `qubits_id` at creation
        (paper arXiv:2412.09781v3 App. A.1 / Fig. 12). This is the paper's
        state injection. Stim-verified by verification/magic_injection.py.

        Mechanism: the qubit's defect pair is created as a U (the two
        tube columns joined by a bottom connector on the initial plane)
        with a ONE-QUBIT GAP — the punctual qubit q*. After the bulk
        measurements, (q*, logical) form a BELL PAIR
        (X_{q*}·X̄ and Z_{q*}·Z̄ are stabilizers — verified), so
        measuring q* in basis B teleports the B eigenstate into the
        logical qubit:
            'X' -> |+/->    'Y' -> |Y>  (the Eq.-32 S-gate resource)
            'Z' -> |0/1>    'A' -> |A> = T magic state, via the
                             (X+Y)/sqrt(2) basis (theta = pi/4)
        Verified operationally for X/Y/Z (exactly the right logical
        eigenstate each time, nothing else, both seeds) + the Bell test;
        the channel is therefore the identity channel on q*, so ANY
        state injects by linearity — including 'A', which is
        non-Clifford and hence outside the stabilizer simulators
        (AerSimulator(method='stabilizer') CANNOT run an 'A' injection;
        use extended_stabilizer/matrix_product_state, or treat the
        injected error rate as an input parameter to distillation, see
        verification/distill_15to1.py: p -> 35 p^3 per 15-to-1 round).

        The injection is NOT topologically protected (q* is one physical
        qubit and the connector region is code-distance 1). Magic states
        must subsequently be distilled ([[15,1,3]] 15-to-1). The
        conditional S in the T-teleport circuit (31) is available
        topologically via S_rebit_dual.

        Effects on the model: records `_injections[qubits_id]` =
        {"connector": [...], "punctual": (x, y, 0), "basis": basis}.
        Pattern-generator contract: connector coords are REMOVED from
        the lattice (defect, byte-matching the stim geometry), q* is
        measured in `basis` INSTEAD of the input-plane logical basis,
        and the rest of the z=0 plane is measured in X (vacuum
        creation — `input_logical_basis` must be "X"). Call BEFORE any
        gate on this qubit (layer must be 0).

        Pipeline. X/Y/Z injections decode end-to-end through
        run_error_corrected. The correlation surface is ANCHORED at q*.
        For an X injection the surface contains q*, for a Z injection it
        terminates on q*, and for a Y injection it does both, split across
        the two pieces of the logical-Ȳ readout. The anchors are kept in
        the solve fallback as an honesty guard, so conjugate-axis readouts
        coin-flip instead of closing a q*-decoupled surface. The Ȳ readout
        of a Y-injected qubit carries a FIXED −1 from the exact Bell
        algebra (X_q*·X̄)(Z_q*·Z̄) = −Y_q*·Ȳ, folded in pipeline.py.
        Checked by verification/_dbg_injection_pipeline.py (X/Y/Z det0,
        conjugate-axis coins, fullU/nogap controls, N=2 spectators).
        sweeps/sweep_injection_distill.py measures p_inj(σ₀) with the
        Clifford probes and feeds it into distill_15to1 (p → ~35p³).
        basis='A' raises in the pattern generator (non-Clifford).
        """
        assert basis in ("X", "Y", "Z", "A")
        assert self.layer == 0, "inject_state replaces the qubit's input"
        assert self.qubit_basis[qubits_id] == "V"
        coords = [c for i, c in self.qubits_index_coordinates
                  if i == qubits_id]
        (x1, y1), (x2, y2) = coords
        assert x1 == x2 and abs(y2 - y1) >= 2, (
            "template needs the standard pair layout: same x, dy >= 2")
        x_t, ylo, yhi = x1, min(y1, y2), max(y1, y2)
        if not hasattr(self, "_injections"):
            self._injections = {}
        assert qubits_id not in self._injections
        # Any dy >= 2 (d-scaling: dy = 2*s2//3 - s2//3). The U bend is the
        # FULL chain of bottom y-links between the holes with a one-qubit
        # gap left at the topmost link (= q*). For dy=2 this is the
        # stim-verified template (one connector link at ylo+0.5, q* at
        # ylo+1.5 = yhi-0.5). The pipeline gives det0 + honesty coins at d
        # in {6,9,12,15}.
        self._injections[qubits_id] = {
            "connector": [(x_t, y_ + 0.5, 0.0)          # removed U bend
                          for y_ in range(int(ylo), int(yhi) - 1)],
            "punctual": (float(x_t), yhi - 0.5, 0.0),   # q*: the gap
            "basis": basis,
        }
        self.gate.append(("inject_state", (qubits_id, basis)))

    def S_rebit(self, qubits_id=0, ir_qubit_id=1):
        """Original form of the rebit S, with j dual (F) and I/R primal
        (V). Kept for regressions only. It does not fit the primal
        register, uses the midline Hadamard inside, and has distance 1.
        The paper's S̄ is `S_rebit_dual(..., closure="arch")` with the
        rescaled settings of diagnostics/ft/s_clearance.py (S_FT,
        `ft_model(d)`).

        Logical PHASE GATE S on rebit `qubits_id` via the paper's rebit
        encoding (arXiv:2412.09781v3 §4.2.2), stim-verified.

        Construction. In the Rudolph-Grover rebit encoding the extra I/R
        rebit carries the complex structure and
            S^RE_j = CNOT_{j,I/R} · CZ_{j,I/R}   (a controlled-XZ),
        pure real Cliffords — NO |Y> magic-state injection. With the
        computational rebit j F-ENCODED and the I/R rebit V-ENCODED, the
        MIXED-SUBLATTICE braid (an open F worldline winding a V hole,
        the paper's Fig-4 knot; verification/rebit_s_mixed_braid.py) is
        natively the
        both-sector-coherent CNOT_{j->I/R}, and both Hadamards of
        CZ = H_a CNOT H_a fall on the V qubit, where the dislocation H
        (Hadamard_dislocation) applies. Using the equivalent S-class form
        S~ = CZ·CNOT (S vs S† differ by a frame-tracked Z̄), the physical
        sequence is
            braid#1 -> H_{I/R} (hcut dislocation + braid-back, x-slab) ->
            braid#2 (winds the fresh pair) -> [terminal H_{I/R} absorbed
            into the I/R readout]
        Verified signatures (gauge-free membership patterns, all four
        (b_a, b_j) input configs): X̄_j -> Y(x)Y-class (det in NO product
        config — the non-CSS smoking gun), Z̄_j -> Z̄_j,
        X̄_{I/R} -> Z̄_j Z̄_{I/R} (joint), nothing enforced (coherent);
        nobraid / unlinked controls give H (x) Id with all-bare patterns.

        Note that FixedCNOTModel.S and FixedCNOTModel.S_physical are NOT
        this gate and are not physical. FixedCNOTModel.S is a
        software-only tableau tape entry (physically identity), and
        FixedCNOTModel.S_physical is the |Y>-teleportation of Ref. [15]
        with a placeholder dual merge. Braided all-V CNOTs and
        CNOT_via_ancilla cannot serve S^RE because their Z sector is
        measured and reprepared.

        Pipeline. The gate decodes end-to-end at the stim-verified
        template geometry (s1=12, s2=6, N=2, STANDARD register: I/R = q0
        V-encoded, j = q1 F-encoded with `qubit_basis=["V","F"]`). The
        readout observables are the membership-verified config-selective
        images:
          run A (in X, out ["Z","X"]): img(X̄_a) joint Z + img(X̄_j) X-string
          run B (in Z, out ["X","Z"]): img(Z̄_j) Z-loop + img(Z̄_a) mixed
              X-string ⊗ Z-chain (fixed −1 sign folded in pipeline.py)
        At p=0 both runs are det0 on both qubits and the conjugate axes
        coin-flip honestly. Only the dy=2 template class is supported.

        Effects on the model: records `_s_rebit` (full verified tube
        template, parametrized to the two qubits' columns); the I/R
        qubit's defect columns move to the fresh pair (x_a + 1);
        `layer` advances by 12 (the verified composite depth).
        """
        assert qubits_id != ir_qubit_id
        assert getattr(self, "_dislocation", None) is None and \
            getattr(self, "_s_rebit", None) is None, (
            "one dislocation-based gate per model supported so far")
        L = self.layer
        coords_a = [c for i, c in self.qubits_index_coordinates
                    if i == ir_qubit_id]
        coords_j = [c for i, c in self.qubits_index_coordinates
                    if i == qubits_id]
        (xa1, ya1), (xa2, ya2) = coords_a
        (xj1, yj1), (xj2, yj2) = coords_j
        assert xa1 == xa2 and abs(ya2 - ya1) == 2 and xj1 == xj2, (
            "template needs standard pair layouts")
        x_a, ylo, yhi = xa1, min(ya1, ya2), max(ya1, ya2)
        x_j = xj1
        assert x_j >= x_a + 4, ("computational rebit must sit east of the "
                                "I/R rebit with clearance for the x-slab")
        z_c = L + 4
        # j is F-encoded during the gate. Pipeline F convention
        # (_pos_for_basis): the dual pair sits WEST of the V-frame anchor
        # columns, holes at (x_j-.5, ylo-.5)/(x_j-.5, yhi-.5). With the
        # standard arrangement(12,6,2) [j = q1 at (9,2),(9,4)] this lands
        # exactly on the stim-verified template holes (8.5,1.5)/(8.5,3.5).
        fj = (x_j - 0.5, ylo - 0.5, yhi - 0.5)
        tubes = [(fj[0], fj[2], 0, None)]                    # hole B straight
        # braid#1: winds the I/R original hole (x_a, ylo), below the cut
        tubes += [(fj[0], fj[1], L, L + 1)]
        tubes += [(x, fj[1], L + 1.5, L + 1.5) for x in range(x_a, x_j)]
        tubes += [(x_a - 0.5, fj[1], L + 2, L + 3),
                  (x_a - 0.5, ylo, L + 3.5, L + 3.5)]
        tubes += [(x, ylo + 0.5, L + 3.5, L + 3.5)
                  for x in range(x_a, x_j)]
        tubes += [(fj[0], ylo + 0.5, z_c, z_c + 3)]          # between braids
        # dislocation-H template on the I/R rebit (cf. Hadamard_dislocation)
        tubes += [
            (x_a, ylo, 0, z_c),
            (x_a + 0.5, ylo + 0.5, z_c + 1, z_c + 2),
            (x_a + 1, ylo + 0.5, z_c + 2.5, z_c + 2.5),
            (x_a + 1.5, ylo + 0.5, z_c + 1, z_c + 2),
            (x_a + 1.5, (ylo + yhi) // 2, z_c + 0.5, z_c + 0.5),
            # narrow fresh pair (midline braid-back template) + bridge
            (x_a + 1, ylo, z_c + 1, None),
            (x_a + 1, ylo + 1, z_c + 1, None),
            (x_a + 1, ylo + 0.5, z_c + 1, z_c + 1),
            (x_a, yhi, 0, None),                             # material line
        ]
        # braid#2: winds the fresh hole (x_a+1, ylo), above the cut
        # (pre coords; punctures follow the material)
        tubes += [(x, ylo + 0.5, z_c + 3.5, z_c + 3.5)
                  for x in range(x_a + 1, x_j)]
        tubes += [(x_a + 0.5, ylo + 0.5, z_c + 4, z_c + 5),
                  (x_a + 0.5, ylo, z_c + 5.5, z_c + 5.5)]
        tubes += [(x, fj[1], z_c + 5.5, z_c + 5.5)
                  for x in range(x_a + 1, x_j)]
        tubes += [(fj[0], fj[1], z_c + 6, None)]             # hole A to top
        self._s_rebit = {
            "y_L": (ylo + yhi) // 2, "z_c": z_c, "w": 1,
            "x_slab": (x_a - 2, x_a + 3),
            "j": qubits_id, "ir": ir_qubit_id, "tubes": tubes,
            # Readout geometry (stim-verified output-plane supports, pre
            # coords). The computational tube j reads
            # as a STANDARD F-pair at (x_j+.5, ylo-.5)/(x_j+.5, yhi-.5); the S
            # coupling shows in the joint image X̄_a -> Z̄_j Z̄_a.
            "x_j": x_j, "x_a": x_a, "ylo": ylo, "yhi": yhi, "s1": self.s1,
        }
        # the I/R qubit teleports to the narrow fresh pair
        fresh_ys = iter([ylo, ylo + 1])
        self.qubits_index_coordinates = [
            (i, [x_a + 1, next(fresh_ys)] if i == ir_qubit_id else c)
            for i, c in self.qubits_index_coordinates]
        self.gate.append(("S_rebit", (qubits_id, ir_qubit_id, L)))
        for _ in range(12):
            self.layer += 1

    def S_rebit_dual(self, qubits_id=0, ir_qubit_id=1, closure="displaced",
                     fresh_sep=1, clear=0.5, core_gap=1, braid_clear=0.5,
                     braid_dz=2, h1=0, h2=0, slab_east=2, _braids=True):
        """DUALIZED logical PHASE GATE S: the computational rebit j stays
        PRIMAL (V-encoded, matching a primal-encoded register) and the one
        shared I/R rebit lives permanently on DUAL (F) tubes — the exact
        sublattice mirror of `S_rebit` (every tube AND the hcut cut
        shifted by -(1/2,1/2,1/2)). Both closures are stim-verified at the
        STANDARD pipeline positions with a 4-config membership truth table
        and nobraid / unlinked controls. With closure="arch" and the
        per-distance settings of diagnostics/ft/s_clearance.py (S_FT,
        `ft_model(d)`) this is the paper's S̄. The default
        closure="displaced" is kept for regressions.

        closure="displaced" (the first dualized template): SINGLE-
        strand F-target H — only the LOWER I/R tube converts (dual cut
        y_L = ylo+1/2); the converted primal staple annihilates by a jog
        on the core; the I/R state teleports to a DISPLACED fresh F pair
        at x_a+1 (anchors move; braid#2' winds the fresh hole).

        closure="arch" (the both-strands arch form, mirroring
        `Hadamard_dislocation_bothstrands(closure="arch")`). The half-cell
        shift is applied to BOTH I/R dual tubes (dual cut y_L = yhi+1/2,
        beyond both holes). The two converted primal legs are CLOSED INTO
        EACH OTHER by the bulk bridge (pair annihilation). The core is
        never touched, so the F-side X-type core-boundary leak channel has
        no line to travel. The linking fresh F pair is X-separated at
        ymid = ylo+1/2 and WALKS BACK to BOTH home columns. This is
        impossible for the single-strand template, where the wide
        partner-merge fails on the F side. The I/R anchors therefore DO
        NOT move, and braid#2' is the exact N/S mirror of braid#1',
        winding the same home hole above the H. Stim checks:
        `verification/_dbg_hbs_arch_ftarget.py` (standalone F-target arch
        H, d∈{6,9}, with a no-closing-bridge control) and
        `verification/rebit_s_dual_arch_composite.py` (composite).

        Physics. The mixed braid's CNOT control is ALWAYS the dual qubit
        (`verification/rebit_s_mirror_braid.py`), so with j primal the
        native braid is CNOT_{I/R->j} and
            S^RE_j = Hbar_IR . Hbar_j . (C . Hbar^F_IR . C) . Hbar_j.
        The composite CORE (this emitter) is braid#1' -> F-target
        dislocation-H on the I/R rebit (dual cut y_L, z_c half-integer;
        `verification/test_hcut_braidback_ftarget.py`) -> braid#2'
        winding the fresh F pair (displaced) or the home hole (arch). The
        outer Hbar_j's and the terminal Hbar_IR are absorbed into the I/O
        bases, as for the terminal H of `S_rebit`. At the template
        settings the depth equals `S_rebit`'s: 2 braids + 1 dislocation-H,
        12 layers.

        Verified signatures (dual image of the original's, X<->Z):
          Zbar_a -> Xbar_j(ring@hole-A) (x) Xbar_ff : det {ZX,ZZ} — the
              S-coupling ZZ det (dual CZ-fingerprint). In the displaced
              geometry the image's j-factor is ring@A, which encircles
              the WINDING strand and is NOT ring@B-equivalent. In the arch
              geometry braid#2' winds in the opposite sense, so ring@A
              and ring@B are equivalent there.
          Xbar_a -> Xbar_j (x) Zbar_ff(ring@LO)     : det {XX,XZ}.
          Xbar_j -> Xbar_j (pure);  Zbar_j -> Y(x)Y-class (the non-CSS
              smoking gun, on the Z input as the dual image demands).
        The F-H readout is DRESSING-FREE (no X_dress analog and no sign
        fold).

        Register: I/R = `ir_qubit_id` F-ENCODED, j = `qubits_id`
        V-ENCODED (`qubit_basis` e.g. ["F","V"] for (ir=0, j=1)) at the
        standard arrangement. The displaced closure supports the dy=2
        template class only (like S_rebit).

        Rescaled arch form (closure="arch" only; the defaults reproduce
        the stim-verified template tube for tube). The I/R part is the
        V arch template (`_arch_h_tubes`, with `fresh_sep`, `clear`) shifted
        by -(1/2, 1/2, 1/2), its cut `core_gap` beyond the upper hole. Each
        braid winds the I/R lower hole at clearance `braid_clear` (a primal
        chain from j around the dual hole and back has length 2c + 2, so
        distance 4 needs 3/2, Raussendorf-Harrington-Goyal 2007 Sec. 6). j's
        home column leaves for each braid and rejoins `braid_dz` layers
        higher; a chain straight across that gap unbraids j, so braid_dz is
        at least the target distance. `h1`
        and `h2` are extra layers between braid#1' and the cut and between
        the walk-back and braid#2'; they keep j at the target distance from
        the arch's primal legs and bridge. The displaced slab ends
        `slab_east` columns east of the fresh pair. Its east edge at the cut
        is a twist line that both j and the I/R tubes can reach with a short
        logical chain, so it sits at least the target distance from each
        (diagnostics/ft/s_clearance.py). Any dy >= 2, and the tubes start
        at z = 0, so Id layers may precede the gate. Settings per distance:
        diagnostics/ft/s_clearance.py (S_FT). `_braids=False` keeps j
        straight (the no-braid control of the Stim verifier).

        Effects on the model: records `_s_rebit` with `dual=True` (full
        tube template, parametrized to the two qubits' columns). For the
        displaced closure the I/R qubit's anchor columns move to the fresh
        pair (x_a + 1) and `layer` advances by 12. For the arch closure
        the anchors stay home and `layer` advances by
        8 + 2 braid_dz + h1 + h2 + (clear - 1/2)."""
        assert qubits_id != ir_qubit_id
        assert closure in ("displaced", "arch")
        assert getattr(self, "_dislocation", None) is None and \
            getattr(self, "_s_rebit", None) is None, (
            "one dislocation-based gate per model supported so far")
        assert getattr(self, "qubit_basis", None) is not None and \
            self.qubit_basis[ir_qubit_id] == "F" and \
            self.qubit_basis[qubits_id] == "V", (
            "S_rebit_dual register: I/R rebit F-encoded, computational "
            "rebit V-encoded (qubit_basis e.g. ['F','V'])")
        L = self.layer
        coords_a = [c for i, c in self.qubits_index_coordinates
                    if i == ir_qubit_id]
        coords_j = [c for i, c in self.qubits_index_coordinates
                    if i == qubits_id]
        (xa1, ya1), (xa2, ya2) = coords_a
        (xj1, yj1), (xj2, yj2) = coords_j
        assert xa1 == xa2 and xj1 == xj2 and abs(ya2 - ya1) == abs(yj2 - yj1), (
            "template needs standard pair layouts")
        assert abs(ya2 - ya1) == 2 or closure == "arch", "displaced closure: dy = 2 only"
        assert closure == "arch" or (fresh_sep, clear, core_gap, braid_clear, braid_dz, h1,
                                     h2, _braids) == (1, 0.5, 1, 0.5, 2, 0, 0, True), (
            "the rescaling options are arch only")
        x_a, ylo, yhi = xa1, min(ya1, ya2), max(ya1, ya2)
        x_j = xj1
        assert x_j >= x_a + 4, ("computational rebit must sit east of the "
                                "I/R rebit with clearance for the x-slab")
        # I/R is F-encoded: pipeline F convention (_pos_for_basis) puts the
        # dual pair WEST of the V-frame anchors: holes (x_a-.5, ylo-.5)/
        # (x_a-.5, yhi-.5). Standard arrangement(12,6,2) [ir = q0 at
        # (3,2),(3,4)] lands exactly on the stim-verified template holes
        # (2.5,1.5)/(2.5,3.5).
        fa = (x_a - 0.5, ylo - 0.5, yhi - 0.5)
        fa1 = fa[0] + 1                       # fresh F column (x_a + .5)
        if closure == "arch":
            # BOTH-STRANDS ARCH F-H template (rebit_s_dual_arch_composite):
            # both F tubes convert (cut beyond both holes), the two primal
            # legs are closed into each other, and the X-separated fresh
            # pair walks back to BOTH home columns at z_move. It is the V
            # arch template on (x_a, ylo..yhi), cut at z_c + 1/2, shifted by
            # -(1/2, 1/2, 1/2) (checked tube for tube against GEOMS["s"]).
            extra = int(clear - 0.5)
            z_lo = L + 1                      # braid#1' south run
            z_hi = z_lo + braid_dz            # braid#1' north run
            z_c = z_hi + 0.5 + h1
            z_move = z_c + 3 + extra
            z_2a = z_move + 0.5 + h2          # braid#2' north run
            z_2b = z_2a + braid_dz            # braid#2' south run
            tubes = [
                (fa[0], fa[1], 0, z_c),                   # both F tubes
                (fa[0], fa[2], 0, z_c),                   #   convert
                (fa[0], fa[1], z_move, None),             # home columns
                (fa[0], fa[2], z_move, None),
            ]
            tubes += [tuple(None if v is None else v - 0.5 for v in t)
                      for t in _arch_h_tubes(x_a, ylo, yhi, z_c + 0.5, fresh_sep, clear)]
        else:
            z_c = L + 3.5
            tubes = [(fa[0], fa[2], 0, None)]  # upper F partner, full height
            # F-dislocation-H template on the I/R rebit (cf. the ftarget
            # braid-back regression, shifted to z_c = L+3.5)
            tubes += [
                (fa[0], fa[1], L, z_c),                       # lower F to cut
                (x_a, ylo, z_c + 1, z_c + 2),                 # V-leg up
                (x_a + 0.5, ylo, z_c + 2.5, z_c + 2.5),       # V-bridge
                (x_a + 1, ylo, z_c + 1, z_c + 2),             # V-leg down
                (x_a + 1, ylo + 0.5, z_c + 0.5, z_c + 0.5),   # jog ON core
                (fa1, fa[1], z_c + 1, None),                  # fresh F pair
                (fa1, fa[1] + 1, z_c + 1, None),
                (fa1, ylo, z_c + 1, z_c + 1),                 # fresh U bridge
            ]
        if closure == "arch":
            # q_j: hole B straight; hole A winds the I/R lower hole (fa[0],
            # fa[1]) twice at clearance c: below the cut (braid#1') and
            # above the walk-back (braid#2', its N/S mirror).
            c = braid_clear
            assert c % 1 == 0.5
            y_s, y_n = int(fa[1] - c), int(fa[1] + c)     # south / north runs
            x_r, x_e = int(fa[0] - c), int(fa[0] + c)     # rise / east end
            tubes += [(x_j, yhi, 0, None)]
            if not _braids:
                tubes += [(x_j, ylo, 0, None)]
            else:
                tubes += [(x_j, ylo, 0, z_lo - 0.5)]
                # braid#1': south step, west at y_s, rise at x_r, north
                # step, east at y_n round the hole, back to the home row
                tubes += [(x_j, y + 0.5, z_lo, z_lo) for y in range(y_s, int(ylo))]
                tubes += [(x + 0.5, y_s, z_lo, z_lo) for x in range(x_r, x_j)]
                tubes += [(x_r, y_s, z_lo + 0.5, z_hi - 0.5)]
                tubes += [(x_r, y + 0.5, z_hi, z_hi) for y in range(y_s, y_n)]
                tubes += [(x + 0.5, y_n, z_hi, z_hi) for x in range(x_r, x_e)]
                tubes += [(x_e, y + 0.5, z_hi, z_hi) for y in range(int(ylo), y_n)]
                tubes += [(x + 0.5, ylo, z_hi, z_hi) for x in range(x_e, x_j)]
                tubes += [(x_j, ylo, z_hi + 0.5, z_2a - 0.5)]   # home column
                # braid#2': the N/S mirror, winding the same home hole
                tubes += [(x + 0.5, ylo, z_2a, z_2a) for x in range(x_e, x_j)]
                tubes += [(x_e, y + 0.5, z_2a, z_2a) for y in range(int(ylo), y_n)]
                tubes += [(x + 0.5, y_n, z_2a, z_2a) for x in range(x_r, x_e)]
                tubes += [(x_r, y_n, z_2a + 0.5, z_2b - 0.5)]
                tubes += [(x_r, y + 0.5, z_2b, z_2b) for y in range(y_s, y_n)]
                tubes += [(x + 0.5, y_s, z_2b, z_2b) for x in range(x_r, x_j)]
                tubes += [(x_j, y_s, z_2b + 0.5, z_2b + 0.5),
                          (x_j, ylo, z_2b + 1.5, None)]
                tubes += [(x_j, y + 0.5, z_2b + 1, z_2b + 1) for y in range(y_s, int(ylo))]
            n_layers = int(z_2b + 3 - L)
            a, b = fresh_sep // 2, (fresh_sep - 1) // 2
            x_slab = (fa[0] - a - 2, fa[0] + 1 + b + slab_east)
            y_L = yhi + core_gap - 0.5
        else:
            # q_j: hole B straight; hole A leaves/re-enters (x_j, ylo)
            tubes += [(x_j, yhi, 0, None)]
            # braid#1': south step, west at ylo-1 (under the I/R hole), rise
            # at x_a-1, north step, back east at ylo
            tubes += [(x_j, ylo, L, L + 0.5),
                      (x_j, ylo - 0.5, L + 1, L + 1)]
            tubes += [(x + 0.5, ylo - 1, L + 1, L + 1)
                      for x in range(x_a - 1, x_j)]
            tubes += [(x_a - 1, ylo - 1, L + 1.5, L + 2.5),
                      (x_a - 1, ylo - 0.5, L + 3, L + 3)]
            tubes += [(x + 0.5, ylo, L + 3, L + 3)
                      for x in range(x_a - 1, x_j)]
            tubes += [(x_j, ylo, L + 3.5, L + 6.5)]           # mid, home column
            # braid#2': west at ylo (the fresh gap row), rise at x_a
            # (west of the fresh column), south step, back east at
            # ylo-1, climb home
            tubes += [(x + 0.5, ylo, L + 7, L + 7)
                      for x in range(x_a, x_j)]
            tubes += [(x_a, ylo, L + 7.5, L + 8.5),
                      (x_a, ylo - 0.5, L + 9, L + 9)]
            tubes += [(x + 0.5, ylo - 1, L + 9, L + 9)
                      for x in range(x_a, x_j)]
            tubes += [(x_j, ylo - 1, L + 9.5, L + 9.5),
                      (x_j, ylo - 0.5, L + 10, L + 10),
                      (x_j, ylo, L + 10.5, None)]
            n_layers = 12
            x_slab = (x_a - 2.5, x_a + 2.5)
            y_L = ylo + 0.5
        self._s_rebit = {
            "y_L": y_L,
            "z_c": z_c, "w": 1,
            "x_slab": x_slab,
            "j": qubits_id, "ir": ir_qubit_id, "tubes": tubes,
            "dual": True, "closure": closure,
            "x_j": x_j, "x_a": x_a, "ylo": ylo, "yhi": yhi, "s1": self.s1,
        }
        if closure != "arch":
            # the I/R qubit teleports to the displaced fresh F pair
            # (arch: walk-back returns it home — anchors unchanged)
            fresh_ys = iter([ylo, ylo + 1])
            self.qubits_index_coordinates = [
                (i, [x_a + 1, next(fresh_ys)] if i == ir_qubit_id else c)
                for i, c in self.qubits_index_coordinates]
        self.gate.append(("S_rebit_dual", (qubits_id, ir_qubit_id, L)))
        for _ in range(n_layers):
            self.layer += 1

    def _encoding_at(self, qubit_id, z):
        """Return the V/F encoding of logical qubit `qubit_id` at z-layer `z`.

        Authoritative per-layer map built from the recorded Hadamard
        transitions: start "V", apply every transition whose layer <= z.
        Used by build_3d_circuit so the correlation-surface constraint loop
        and readout see the encoding that holds at each z (the V->F flip
        happens partway through a Hadamard, not at its end layer).

        A qubit with NO recorded transitions is constant at its declared
        `qubit_basis` encoding (e.g. the rebit-S computational qubit is
        F-encoded from layer 0). The "V" start applies only to the
        transition-carrying worldline-Hadamard models, which all begin V."""
        trans = sorted(self._encoding_transitions.get(qubit_id, []))
        if not trans:
            if hasattr(self, "qubit_basis"):
                return self.qubit_basis[qubit_id]
            return "V"
        basis = "V"
        for (z_trans, new_b) in trans:
            if z >= z_trans:
                basis = new_b
        return basis

    def get_left_out_stabilizers(self):
        return self.left_out_stabilizers
    
    def get_defect_tubes_primal(self):
        # We group the primal holes by their logical qubit and use connected components
        # to correctly join closed caps and separate temporally disjoint reopening holes.
        tubes_dict = {}
        points_by_qid = {}
        
        for stab in self.left_out_stabilizers:
            if stab[3] != "V":
                continue
            
            x, y, layer, _, q_id, flag = stab
            if q_id not in points_by_qid:
                points_by_qid[q_id] = []
            points_by_qid[q_id].append((x, y, layer, flag))
            
        for q_id, pts_with_flags in points_by_qid.items():
            pts = [(p[0], p[1], p[2]) for p in pts_with_flags]
            flags = [p[3] for p in pts_with_flags]
            
            n = len(pts)
            import networkx as nx
            G = nx.Graph()
            for i in range(n):
                G.add_node(i)
                
            for i in range(n):
                for j in range(i + 1, n):
                    # Connect if Chebyshev distance == 1
                    if max(abs(pts[i][0] - pts[j][0]), abs(pts[i][1] - pts[j][1]), abs(pts[i][2] - pts[j][2])) == 1:
                        G.add_edge(i, j)
                        
            components = list(nx.connected_components(G))
            
            for comp_group in components:
                defect_edges = set()
                comp_edges = [(pts[i], pts[j]) for (i, j) in G.edges() if i in comp_group and j in comp_group]
                
                # Route a path of primal edges (Manhattan routing) between adjacent points
                for p1, p2 in comp_edges:
                    curr = list(p1)
                    target = list(p2)
                    
                    # Route x
                    while curr[0] != target[0]:
                        step = 1 if curr[0] < target[0] else -1
                        defect_edges.add(((curr[0] + curr[0] + step) / 2.0, curr[1], curr[2]))
                        curr[0] += step
                        
                    # Route y
                    while curr[1] != target[1]:
                        step = 1 if curr[1] < target[1] else -1
                        defect_edges.add((curr[0], (curr[1] + curr[1] + step) / 2.0, curr[2]))
                        curr[1] += step
                        
                    # Route z
                    while curr[2] != target[2]:
                        step = 1 if curr[2] < target[2] else -1
                        defect_edges.add((curr[0], curr[1], (curr[2] + curr[2] + step) / 2.0))
                        curr[2] += step

                # Determine representative flag
                comp_flags = [flags[i] for i in comp_group]
                # In python, max with key=list.count gets the mode.
                dominant_flag = max(set(comp_flags), key=comp_flags.count)
                
                key = (q_id, dominant_flag)
                if key in tubes_dict:
                    suffix = 1
                    while (q_id, f"{dominant_flag}_{suffix}") in tubes_dict:
                        suffix += 1
                    key = (q_id, f"{dominant_flag}_{suffix}")
                    
                tubes_dict[key] = list(defect_edges)

        # Raw-coordinate channel (Hadamard_full overlap slabs). No-op when
        # empty — the default for every validated gate.
        extra = getattr(self, "_extra_primal_defects", None)
        if extra:
            tubes_dict[("_extra", "H")] = list(extra)

        return tubes_dict

    def get_defect_tubes_dual(self):
        # We group the dual holes by their logical qubit and use connected components
        # to correctly join closed caps and separate temporally disjoint reopening holes.
        points_by_qid = {}
        left_out_stabilizers = self.get_left_out_stabilizers()
        start_and_end_face = []
        for stab in left_out_stabilizers:
            if stab[2] % 1 != 0:
                x, y, layer, _, q_id, flag = stab
                start_and_end_face.append((x, y, layer))
        for stab in left_out_stabilizers:
            if stab[3] != "F":
                continue
            x, y, layer, _, q_id, flag = stab
            if q_id not in points_by_qid:
                points_by_qid[q_id] = []
            points_by_qid[q_id].append((x, y, layer))
        
        tubes_dict = {}
        for q_id, pts in points_by_qid.items():
            defect_edges = set(pts)
            n = len(pts)
            
            for i in range(n):
                for j in range(i + 1, n):
                    p1 = pts[i]
                    p2 = pts[j]
                    dx = p2[0] - p1[0]
                    dy = p2[1] - p1[1]
                    dz = p2[2] - p1[2]
                    
                    if abs(dx) <= 1 and abs(dy) <= 1 and abs(dz) <= 1:
                        # Only add the bridging face qubit between adjacent layers (abs(dz) == 1)
                        if abs(dx) + abs(dy) + abs(dz) == 2 and abs(dz) == 1:
                            mid_x = p1[0] + dx / 2.0
                            mid_y = p1[1] + dy / 2.0
                            mid_z = p1[2] + dz / 2.0
                            defect_edges.add((mid_x, mid_y, mid_z))
            # Keep ``defect_edges`` as a set so end-cap pruning runs in
            # O(1) per check and handles the case where the same end-cap
            # is referenced by multiple start/end faces (which a list +
            # ``.remove()`` would only handle once).
            for x, y, z in start_and_end_face:
                defect_edges.discard((x, y, z + 1))
                defect_edges.discard((x, y, z - 1))
            tubes_dict[q_id] = list(defect_edges)

        # Raw-coordinate channel (Hadamard_full overlap slabs). No-op when
        # empty — the default for every validated gate.
        extra = getattr(self, "_extra_dual_defects", None)
        if extra:
            tubes_dict["_extra"] = list(extra)

        return tubes_dict

    '''def get_defect_tubes_dual(self):
        tubes_dict = {}
        points_by_qid = {}
        
        for stab in self.left_out_stabilizers:
            if stab[3] != "F":
                continue
            
            x, y, layer, _, q_id, flag = stab
            if q_id not in points_by_qid:
                points_by_qid[q_id] = []
            points_by_qid[q_id].append((x, y, layer, flag))
            
        for q_id, pts_with_flags in points_by_qid.items():
            pts = [(p[0], p[1], p[2]) for p in pts_with_flags]
            flags = [p[3] for p in pts_with_flags]
            
            n = len(pts)
            import networkx as nx
            G = nx.Graph()
            for i in range(n):
                G.add_node(i)
                
            for i in range(n):
                for j in range(i + 1, n):
                    # Connect if Chebyshev distance <= 1.5 (dual points can be at half integers)
                    if max(abs(pts[i][0] - pts[j][0]), abs(pts[i][1] - pts[j][1]), abs(pts[i][2] - pts[j][2])) <= 1.5:
                        G.add_edge(i, j)
                        
            components = list(nx.connected_components(G))
            
            for comp_group in components:
                defect_edges = set()
                # A valid dual point in left_out_stabilizers is already a dual Z-link
                for i in comp_group:
                    defect_edges.add(tuple(pts[i]))
                    
                comp_edges = [(pts[i], pts[j]) for (i, j) in G.edges() if i in comp_group and j in comp_group]
                
                # Route a path of dual edges (Manhattan routing) between adjacent points
                for p1, p2 in comp_edges:
                    curr = list(p1)
                    target = list(p2)
                    
                    while curr != target:
                        dx = target[0] - curr[0]
                        dy = target[1] - curr[1]
                        dz = target[2] - curr[2]
                        
                        if dx != 0:
                            step = 1 if dx > 0 else -1
                            z_step = 0.5 if dz >= 0 else -0.5
                            defect_edges.add((curr[0] + step / 2.0, curr[1], curr[2] + z_step))
                            curr[0] += step
                            if dz != 0:
                                curr[2] += (1 if dz > 0 else -1)
                            else:
                                defect_edges.add(tuple(curr))
                                
                        elif dy != 0:
                            step = 1 if dy > 0 else -1
                            z_step = 0.5 if dz >= 0 else -0.5
                            defect_edges.add((curr[0], curr[1] + step / 2.0, curr[2] + z_step))
                            curr[1] += step
                            if dz != 0:
                                curr[2] += (1 if dz > 0 else -1)
                            else:
                                defect_edges.add(tuple(curr))
                                
                        elif dz != 0:
                            step = 1 if dz > 0 else -1
                            curr[2] += step
                            defect_edges.add(tuple(curr))

                # Determine representative flag
                comp_flags = [flags[i] for i in comp_group]
                dominant_flag = max(set(comp_flags), key=comp_flags.count)
                
                key = (q_id, dominant_flag)
                if key in tubes_dict:
                    suffix = 1
                    while (q_id, f"{dominant_flag}_{suffix}") in tubes_dict:
                        suffix += 1
                    key = (q_id, f"{dominant_flag}_{suffix}")
                    
                tubes_dict[key] = list(defect_edges)
            
        return tubes_dict'''


    def get_gates(self):
        return self.gate
    
    def get_gates_qubit_coor_operation(self, gate_id):
        gate = self.get_gates()[gate_id]
        gate_name, qubits_id_layer = gate
        qubits_coordinates_and_gate = []
        for vertex1_coor, vertex2_coor in qubits_id_layer:
            x, y, z = get_qubit_coordinates(vertex1_coor, vertex2_coor)
            qubits_coordinates_and_gate.append([(x, y, z), gate_name])
        return qubits_coordinates_and_gate


# ══════════════════════════════════════════════════════════════════════════════
# Core: build parity check matrices and logical operators
# ══════════════════════════════════════════════════════════════════════════════

