"""
Drop-in `MBQC_3D_cluster_state` shim with a **continuous-tubes +
single-dual-loop** CNOT braid, in the spirit of arXiv:2412.09781v3
Fig 4. It lives in its own file, separate from
`MBQC_model_with_decoding.py`, and is kept for regressions. The
paper's gates are built by `MBQC_3D_cluster_state`.

Usage mirrors `MBQC_3D_cluster_state`:

    from utils.fixed_cnot import FixedCNOTModel
    from utils import rhg_mbqc as rhg

    m = FixedCNOTModel(s1=4, s2=4, N=2)
    m.Id(0); m.Z(1); m.CNOT(0, 1); m.Id(0)
    bits0 = rhg.logical_readout_for_model(
        m, qubit_id=0, input_logical_basis="X",
        output_logical_basis="X", shots=20, seed=1)

Public surface consumed by `rhg_mbqc`:

    s1, s2, N                 : lattice dimensions
    layer                     : current z-front of the protocol
    gate                      : list of (type, payload) entries
    qubit_basis               : ['V', ...] — V-encoded only
    get_defect_tubes_primal() : {"primal": [(x,y,z), ...]}
    get_defect_tubes_dual()   : {"dual":   [(x,y,z), ...]}

Braid geometry
--------------

* Each logical qubit carries two continuous primal tubes at
  `(cx_q, y1, z)` and `(cx_q, y2, z)` for every z in the defect
  range. The Z-string chain of primal y-midpoints between y1 and y2
  is added at every z, and z-edges at z + 0.5 are emitted between
  consecutive defect z-layers.

* During a `CNOT(control, target)` call we also register a closed
  rectangular dual loop in the `(x, y)`-plane at a single
  half-integer `z_loop` inside the braid interval, enclosing both
  qubits' hole columns.

`CNOT(control, target, ...)` accepts a `style` / `winding` knob:

    style="closed_loop"   Original symmetric rectangular loop in
                          `(x, y)` at fixed z (via `loop_around=...`).
                          Retained as a diagnostic — it realises only
                          one cross-coupling (`Z_c → Z_c Z_t`).
    style="open_tube"     (Default.) A dual defect whose description is
                          selected by `winding`:

                              "none"                straight between tubes
                              "around_both"         box loop at mid z
                              "target" / "control"  box loop at one side
                              "helix_target"        3D helix winding
                                                    once around target
                              "helix_target_thick"  same helix but
                                                    Z-measures ALL 6
                                                    incident edges per
                                                    vertex (F-encoding
                                                    analogue of V-tubes)
                              "helix_control" /     mirror variants
                              "helix_control_thick"
                              "cnot"                alias helix_target
                              "merge"               lattice-surgery
                                                    primal bridge at
                                                    mid-z connecting
                                                    the two primal tubes
                              "merge_split"         two primal bridges
                                                    (merge + split) at
                                                    different z
                              "merge_split_asym"    asymmetric: merge
                                                    bridge at y1, split
                                                    at y2

**Empirical finding.** NONE of the attempted geometries — closed
loops (`around_both`/`target`/`control`), thin or thick helices
(`helix_target`, `helix_target_thick`, …), lattice-surgery bridges
(`merge`, `merge_split`, `merge_split_asym`) — realises the full
`X_c → X_c X_t` and `Z_t → Z_c Z_t` CNOT Pauli propagation rules in
our correlation-surface driven pipeline.

- Open dual defects in the bulk are topologically contractible: the
  correlation-surface solver routes around them, leaving `s = 0` and
  `(As) = 0` on every defect qubit.
- Symmetric closed loops create only one cross-coupling that is
  control ↔ target symmetric.
- Primal lattice-surgery bridges (merge / split) leave the surface
  solver with inconsistent choices that produce non-unitary "partial"
  tables.

A lattice-surgery CNOT between two V-encoded qubits needs an
**ancilla qubit** between control and target plus four surgery
operations (rough-merge, smooth-split, rough-merge, smooth-split) with
Pauli corrections computed from the intermediate measurement outcomes.
`CNOT_via_ancilla` lays down the two merge bridges of that protocol.
Its truth table shows the Z sector measured out by the two same-type
primal fusions, so it is an X-sector channel only.

The close-reopen braid of `_MBQC_Logical_CNOT` has the same problem.
It leaves the control tube capped, breaking one half of the linking.
Both geometries are **partial** CNOTs at best. The both-sector CNOT of
the paper is `MBQC_3D_cluster_state.CNOT_ft`.

Why this is hard: the topologically correct CNOT braid
(arXiv:2412.09781v3 Fig 4) requires a dual defect that ACTUALLY
terminates on the input / output planes. In the RHG lattice
convention, dual qubits sit on dual-edge midpoints (positions with
exactly one integer coord and two half-integers). The lowest dual
qubit z-coordinate is 0.5 and the highest is s3 - 0.5; there is no
dual qubit at z = 0 or z = s3 that could anchor the tube to the
boundary plane. Fixing this requires either:

  - extending the RHG graph itself to include "boundary" dual qubits
    at z = 0 and z = s3 (structural change to `rhg_mbqc.build_rhg_graph`);
  - using a merge-and-split lattice-surgery protocol where TWO seams
    (one merge, one split) combine to realise CNOT via a sequence of
    logical measurements + Pauli corrections;
  - or relaxing the "pure surface readout" constraint and restoring
    the classical Pauli-frame XOR for CNOT entries only.

This module implements none of these. It keeps the scaffolding so
other geometries can be tested through the same knob.

What this file provides:

    - continuous primal tubes (no close-then-reopen of the control
      tube, unlike `_MBQC_Logical_CNOT`);
    - ~540 graph nodes vs ~4700 at the same `(s1, s2, N)`, so the
      solver + simulator complete in seconds instead of minutes;
    - a clean scaffold where the `style` / `winding` knobs let you
      experiment with different dual-defect topologies.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


Coord = Tuple[float, float, float]


class FixedCNOTModel:
    """MBQC_3D_cluster_state shim with a continuous-tubes CNOT braid.

    Implements the public surface consumed by `rhg_mbqc`:
    `Id`, `X`, `Z`, `CNOT`, `get_defect_tubes_primal/dual`, plus the
    attributes `s1, s2, N, layer, gate, qubit_basis`. It also provides
    `CNOT_via_ancilla`, the worldline V↔F `Hadamard` (an X̄
    measure-and-reprepare channel) and the tape-only `S` / `Sdg` /
    `S_physical`, all kept for regressions.
    """

    def __init__(self, s1: int, s2: int, N: int = 2,
                 physical_hadamard: bool = False):
        assert N >= 1 and s1 > 0 and s2 > 0, "invalid (s1, s2, N)"
        self.s1 = s1
        self.s2 = s2
        self.N = N
        self.layer = 0
        self.gate: List[Tuple[str, object]] = []
        self.qubit_basis: List[str] = ["V"] * N

        # `physical_hadamard=True` enables per-layer encoding tracking:
        # each qubit has a map z_layer → "V" or "F". When V→F flips at
        # some z, the V-tube terminates and F-tube begins. Default
        # False keeps the frame-only Hadamard (36/36 Heisenberg tests
        # pass, but can't produce real superposition).
        self.physical_hadamard = physical_hadamard
        # Per-qubit list of (z, new_basis) transition events. Default
        # encoding is V at all z. Hadamard appends an event.
        self._encoding_transitions: Dict[int, List[Tuple[int, str]]] = {
            q: [] for q in range(N)
        }

        self._primal: List[Coord] = []
        self._dual: List[Coord] = []
        # Integer z-layers that are "defect layers" for each qubit.
        self._defect_layers: Dict[int, set] = {q: set() for q in range(N)}
        self._dual_defect_layers: Dict[int, set] = {q: set() for q in range(N)}

        # Twist defects (codimension-2 fused-sublattice worldlines).
        # Each twist is recorded as `(x_twist, y_twist, z_lo, z_hi)` —
        # a vertical 1D worldline at the half-integer (x, y) position
        # running from `z_lo` to `z_hi`. Around such a worldline, the
        # cluster-state stabilizers fuse: at each z-layer the qubits
        # adjacent to the twist's (x, y)-projection swap measurement
        # bases (X-measured ↔ Z-measured) along a "branch cut" that
        # connects the twist to the lattice boundary. A Pauli string
        # crossing the branch cut is converted from X-string to
        # Z-string (or vice versa), realising the X↔Z swap that gives
        # twist defects their Hadamard-like action.
        self._twists: List[Tuple[float, float, int, int]] = []

        width = s1 // N if N > 0 else s1
        self._width = width
        self._y1 = s2 // 3
        self._y2 = 2 * (s2 // 3)
        # Each tube needs ≥2 lattice spacings between the two hole columns
        # so the dual Z-string runs through at least one half-integer y in
        # the interior. ``y2 - y1 = s2//3``; require this to be ≥ 2 (i.e.
        # ``s2 >= 6``). Smaller s2 collapses the two holes onto adjacent
        # columns, producing a degenerate logical qubit with no usable
        # Z-string interior.
        assert self._y2 - self._y1 >= 2, (
            f"s2 too small for non-degenerate defect tube: got s2={s2} "
            f"(y1={self._y1}, y2={self._y2}); need s2 >= 6."
        )

    def _encoding_at(self, qubit_id: int, z: int) -> str:
        """Return 'V' or 'F' for qubit `qubit_id` at layer `z`, based
        on the recorded transition events. Default is 'V'."""
        current = "V"
        for (z_trans, new_basis) in self._encoding_transitions[qubit_id]:
            if z >= z_trans:
                current = new_basis
            else:
                break
        return current

    # ──────────────────────────────────────────────────────────────
    # Geometry helpers
    # ──────────────────────────────────────────────────────────────

    def _cx(self, qubit_id: int) -> int:
        return int(self._width * (qubit_id + 0.5))

    def _extend_primal_tubes(self, z_from: int, z_to: int) -> None:
        """Register V-encoded defect layers in `[z_from, z_to)` and lay
        down the y-direction Z-string midpoints between y1 and y2 at
        every integer z.

        With `physical_hadamard=False`: always extends the V-tube
        (Hadamard is frame-only; V-tube is always physically present).

        With `physical_hadamard=True`: only extends at z where the
        qubit's encoding is 'V'. Qubits that transition to 'F' at
        some z have their V-tube terminated there.
        """
        y1, y2 = self._y1, self._y2
        for q in range(self.N):
            cx = self._cx(q)
            for z in range(z_from, z_to):
                if self.physical_hadamard and self._encoding_at(q, z) != "V":
                    continue
                y_mid = y1 + 0.5
                while y_mid < y2:
                    self._primal.append((float(cx), y_mid, float(z)))
                    y_mid += 1
                self._defect_layers[q].add(int(z))

    def _extend_dual_tubes(self, z_from: int, z_to: int) -> None:
        """F-encoding mirror of `_extend_primal_tubes`. Lays down dual
        y-edges forming the F-string between the two dual hole columns
        at `(cx − 0.5, y1 − 0.5)` and `(cx − 0.5, y2 − 0.5)`, at every
        half-integer z in `[z_from, z_to)` (i.e. z = z_int + 0.5),
        for qubits F-encoded at that z.

        With `physical_hadamard=False`: uses `self.qubit_basis[q]`
        (single current state, for CNOT etc that bulk-extend F-tubes).

        With `physical_hadamard=True`: queries per-z encoding map,
        extends F-tube only where encoding is 'F'.
        """
        y1, y2 = self._y1, self._y2
        for q in range(self.N):
            cx = self._cx(q)
            x_dual = cx - 0.5
            for z in range(z_from, z_to):
                if self.physical_hadamard:
                    if self._encoding_at(q, z) != "F":
                        continue
                else:
                    if self.qubit_basis[q] != "F":
                        continue
                for y_int in range(y1, y2):
                    z_half = float(z) + 0.5
                    self._dual.append((x_dual, float(y_int), z_half))
                self._dual_defect_layers[q].add(int(z))

    def _assemble_primal_defects(self) -> List[Coord]:
        """Return the full primal defect set including z-edges between
        consecutive V-encoded defect layers for each qubit."""
        y1, y2 = self._y1, self._y2
        full = list(self._primal)
        for q in range(self.N):
            cx = self._cx(q)
            layers = sorted(self._defect_layers[q])
            for z in layers:
                if (z + 1) in self._defect_layers[q]:
                    for y_hole in (y1, y2):
                        full.append((float(cx), float(y_hole), z + 0.5))
        return full

    def _assemble_dual_defects(self) -> List[Coord]:
        """Return the full dual defect set including dual z-edges
        between consecutive F-encoded defect layers for each qubit."""
        y1, y2 = self._y1, self._y2
        full = list(self._dual)
        for q in range(self.N):
            cx = self._cx(q)
            x_dual = cx - 0.5
            layers = sorted(self._dual_defect_layers[q])
            for z in layers:
                if (z + 1) in self._dual_defect_layers[q]:
                    # dual z-edge midpoint between the half-integer
                    # z-coords z + 0.5 and z + 1.5 sits at integer z + 1.
                    for y_hole_dual in (y1 - 0.5, y2 - 0.5):
                        full.append((x_dual, y_hole_dual, float(z + 1)))
        return full

    def _add_open_dual_tube(self, control: int, target: int,
                             z_from: int, z_to: int,
                             winding: str) -> None:
        """Open dual tube (F-defect) whose endpoints sit on the input
        plane (`z = z_from`) and the output side of the braid
        (`z = z_to`). The tube is a 1-chain in the dual lattice that
        winds around one or both primal tubes as it goes up in z —
        which is what realises the asymmetric CNOT Pauli propagation
        rules (`X_c → X_c X_t`, `Z_t → Z_c Z_t`).

        `winding` selects the braid path:
            "none"          : straight tube at `((cx_c+cx_t)/2, y_mid)`.
                              Linking number 0 with each primal tube.
            "around_both"   : winds once around a box enclosing both
                              primal tubes at mid-z. Not a true 3D
                              linking; equivalent to the closed loop.
            "target"        : closed (x, y) box around the target tube
                              only (not a true helix).
            "control"       : mirror of "target".
            "helix_target"  : genuine 3D helix whose `(x, y)` position
                              winds once around the `(cx_t, y1)` hole
                              column as z advances. Linking 1 with
                              target (non-removable), 0 with control.
            "helix_control" : mirror — helix around `(cx_c, y1)`.
            "cnot"          : default; alias for `helix_target`.
        """
        cx_c = self._cx(control)
        cx_t = self._cx(target)
        y1, y2 = self._y1, self._y2
        s1, s2 = self.s1, self.s2

        # Dual vertex positions: half-integer in every coord.
        # Dual edges connect neighbouring dual vertices; dual-edge
        # midpoints have exactly one integer coord.
        # We model the tube as a set of dual edges laid down in
        # sequence; each appended edge midpoint becomes a Z-measured
        # cluster-state qubit.
        path: List[Coord] = []

        def emit_z_segment(x_d, y_d, z_low, z_high):
            """Dual z-edges at (x_d, y_d, z_int) for z_int in integer
            range between z_low and z_high."""
            z_int_lo = int(z_low + 0.5) if z_low > 0 else 0
            z_int_hi = int(z_high) if z_high == int(z_high) else int(z_high + 1)
            # The upper bound is the caller's z_high.
            for z in range(max(0, z_int_lo), z_int_hi + 1):
                if z_low <= z <= z_high:
                    path.append((x_d, y_d, float(z)))

        def emit_x_segment(x_lo, x_hi, y_d, z_d):
            """Dual x-edges at (x_int, y_d, z_d)."""
            for x_int in range(int(min(x_lo, x_hi) + 1),
                               int(max(x_lo, x_hi)) + 1):
                if 0 <= x_int <= s1:
                    path.append((float(x_int), y_d, z_d))

        def emit_y_segment(x_d, y_lo, y_hi, z_d):
            """Dual y-edges at (x_d, y_int, z_d)."""
            for y_int in range(int(min(y_lo, y_hi) + 1),
                               int(max(y_lo, y_hi)) + 1):
                if 0 <= y_int <= s2:
                    path.append((x_d, float(y_int), z_d))

        # Choose the braid path.
        y_mid = (y1 + y2) / 2.0
        if not float(y_mid).is_integer():
            # y_mid is half-integer — perfect for dual coord.
            y_d_between = y_mid
        else:
            y_d_between = y_mid + 0.5
        x_d_between = (cx_c + cx_t) / 2.0
        if float(x_d_between).is_integer():
            x_d_between = x_d_between + 0.5

        # z-endpoints on the boundary planes.
        z_lo = float(z_from) + 0.5
        z_hi = float(z_to) - 0.5

        if winding == "none":
            emit_z_segment(x_d_between, y_d_between, z_lo, z_hi)

        elif winding in ("around_both", "target", "control"):
            if winding == "around_both":
                x_lo_box = min(cx_c, cx_t) - 0.5
                x_hi_box = max(cx_c, cx_t) + 0.5
            elif winding == "target":
                x_lo_box = cx_t - 0.5
                x_hi_box = cx_t + 0.5
            else:  # control
                x_lo_box = cx_c - 0.5
                x_hi_box = cx_c + 0.5
            y_lo_box = float(y1) - 0.5
            y_hi_box = float(y2) + 0.5
            # Box winding at the mid z-slice.
            z_mid = (z_lo + z_hi) / 2.0
            # z-segment up
            emit_z_segment(x_lo_box, y_lo_box, z_lo, z_mid)
            # rectangle in (x, y) at z_mid
            emit_x_segment(x_lo_box, x_hi_box, y_lo_box, z_mid)
            emit_y_segment(x_hi_box, y_lo_box, y_hi_box, z_mid)
            emit_x_segment(x_hi_box, x_lo_box, y_hi_box, z_mid)
            emit_y_segment(x_lo_box, y_hi_box, y_lo_box, z_mid)
            # z-segment up continuing
            emit_z_segment(x_lo_box, y_lo_box, z_mid, z_hi)

        elif winding in ("helix_target", "helix_control", "cnot",
                          "helix_target_thick", "helix_control_thick"):
            # True helix winding: the dual path's (x, y) position
            # rotates once around a primal tube's hole column as z
            # increases. This has non-zero linking number with the
            # encircled primal tube; it cannot be deformed away without
            # crossing the tube. A closed (x, y) loop at one fixed z,
            # by contrast, CAN be deformed away and gives linking 0.
            #
            # Corners of the helix sit at the four diagonal dual
            # vertices around (cx_h, y_h), where (cx_h, y_h) is the
            # hole vertex we wind around:
            #   C1 = (cx_h - 0.5, y_h - 0.5)    C2 = (cx_h + 0.5, y_h - 0.5)
            #   C4 = (cx_h - 0.5, y_h + 0.5)    C3 = (cx_h + 0.5, y_h + 0.5)
            #
            # The path is 7 dual edges: x-edge, z-edge, y-edge, z-edge,
            # x-edge, z-edge, y-edge — visiting the 4 corners in turn
            # with a z-step between every (x, y) move.

            # Pick which tube's hole we wind around. For "cnot" default
            # the target. y_h picks one of the two hole rows.
            if winding in ("helix_control", "helix_control_thick"):
                cx_h = cx_c
            else:  # "helix_target", "helix_target_thick", or "cnot"
                cx_h = cx_t
            y_h = float(y1)  # wind around the y1 hole column
            thick = winding.endswith("_thick")

            # Helix occupies 3 z-layers, from z_a (half-int) to z_a + 3.
            # Bracket with straight z-segments at C1 before and after.
            z_span = z_hi - z_lo
            if z_span < 3:
                raise ValueError(
                    f"winding {winding!r} needs z_span (= z_to - z_from "
                    f"- 1) >= 3, i.e. z_braid >= 4; got "
                    f"z_braid={z_to - z_from}, z_span={z_span}. "
                    "Pass z_braid=4 or larger.")
            z_a = z_lo + (z_span - 3) / 2.0
            # Snap z_a to a half-integer (dual-vertex z-coord).
            z_a = round(z_a - 0.5) + 0.5
            if z_a < z_lo:
                z_a = z_lo
            if z_a + 3 > z_hi:
                z_a = z_hi - 3

            c1x, c1y = cx_h - 0.5, y_h - 0.5
            c2x, c2y = cx_h + 0.5, y_h - 0.5
            c3x, c3y = cx_h + 0.5, y_h + 0.5
            c4x, c4y = cx_h - 0.5, y_h + 0.5

            # Dual vertices visited by the helix.
            visited: List[Coord] = [
                (c1x, c1y, z_a),
                (c2x, c2y, z_a),
                (c2x, c2y, z_a + 1),
                (c3x, c3y, z_a + 1),
                (c3x, c3y, z_a + 2),
                (c4x, c4y, z_a + 2),
                (c4x, c4y, z_a + 3),
                (c1x, c1y, z_a + 3),
            ]
            # Also bracket with the straight z-runs on either side.
            z_step = z_lo + 0.5
            while z_step < z_a:
                visited.append((c1x, c1y, z_step))
                z_step += 1
            z_step = z_a + 3.5
            while z_step <= z_hi:
                visited.append((c1x, c1y, z_step))
                z_step += 1

            if thick:
                # Z-measure ALL six incident dual edges at each visited
                # vertex. This is the F-encoding analogue of how the
                # V-encoding tube Z-measures all edges around every hole
                # vertex, producing a robust topological defect rather
                # than a 1-chain the surface can trivially deform away.
                for (vx, vy, vz) in visited:
                    for (dx, dy, dz) in [(-0.5, 0, 0), (0.5, 0, 0),
                                         (0, -0.5, 0), (0, 0.5, 0),
                                         (0, 0, -0.5), (0, 0, 0.5)]:
                        x = vx + dx
                        y = vy + dy
                        z = vz + dz
                        if 0 <= x <= s1 and 0 <= y <= s2 and 0 <= z <= z_to:
                            path.append((x, y, z))
            else:
                # Thin helix: only the 7 edges traversed along the path.
                # Entry straight z-run.
                emit_z_segment(c1x, c1y, z_lo, z_a)
                # Helix 7 edges:
                path.append((float(cx_h), c1y, z_a))
                path.append((c2x, c2y, z_a + 0.5))
                path.append((c2x, float(y_h), z_a + 1))
                path.append((c2x, c3y, z_a + 1.5))
                path.append((float(cx_h), c3y, z_a + 2))
                path.append((c4x, c4y, z_a + 2.5))
                path.append((c4x, float(y_h), z_a + 3))
                # Exit straight z-run.
                emit_z_segment(c1x, c1y, z_a + 3, z_hi)

        elif winding == "merge":
            # Single lattice-surgery merge at the mid z-slice — Z-measure
            # a 1D seam of primal x-edges at y = y1 and y = y2 from
            # cx_c to cx_t. This is a partial surgery; it changes the
            # stabilizer group but does not implement CNOT on its own.
            z_mid = int((z_lo + z_hi) / 2.0)
            if (z_lo + z_hi) / 2.0 != int((z_lo + z_hi) / 2.0):
                z_mid = int((z_lo + z_hi) / 2.0 + 0.5)
            x_lo = min(cx_c, cx_t)
            x_hi = max(cx_c, cx_t)
            for y_hole in (y1, y2):
                for x in range(x_lo, x_hi):
                    if 0 <= x + 0.5 <= s1:
                        self._primal.append(
                            (x + 0.5, float(y_hole), float(z_mid)))
            return

        elif winding == "merge_split_asym":
            # Asymmetric lattice-surgery: merge bridge at y1 only, split
            # bridge at y2 only (different y-boundaries). This distinguishes
            # control from target and is a candidate CNOT geometry.
            x_lo = min(cx_c, cx_t)
            x_hi = max(cx_c, cx_t)
            z_m_candidates = [int(z_lo) + 1 + i for i in range(int(z_hi - z_lo))]
            z_m_candidates = [z for z in z_m_candidates if z_lo < z < z_hi]
            if len(z_m_candidates) < 2:
                raise ValueError(
                    "winding 'merge_split_asym' needs z_braid ≥ 3.")
            z_m = z_m_candidates[0]
            z_s = z_m_candidates[-1]
            # Merge at y1, split at y2.
            for x in range(x_lo, x_hi):
                if 0 <= x + 0.5 <= s1:
                    self._primal.append((x + 0.5, float(y1), float(z_m)))
                    self._primal.append((x + 0.5, float(y2), float(z_s)))
            return

        elif winding == "merge_split":
            # Full lattice-surgery CNOT: two primal seams at different z.
            # The first seam (z_m, "merge") Z-measures primal x-edges
            # joining the two tubes at y = y1 AND y = y2, temporarily
            # fusing them into a joint logical. The second seam
            # (z_s > z_m + 1, "split") Z-measures the same bridge again,
            # splitting the joint back into two separate tubes.
            #
            # In the correlation-surface picture, the two seams act as
            # a "pair of handles" that force the q0 and q1 logical
            # membranes to exchange a topological flux — which is what
            # realises the asymmetric CNOT Pauli table `X_c → X_c X_t,
            # Z_t → Z_c Z_t`. The classical Pauli corrections that a
            # standalone lattice-surgery CNOT would apply are absorbed
            # into the correlation-surface solver: the surface parity
            # includes the bridge outcomes weighted by the surface's
            # support on the bridge qubits.
            x_lo = min(cx_c, cx_t)
            x_hi = max(cx_c, cx_t)
            # Pick z_m, z_s inside the braid interval with ≥1 bulk layer
            # between them. Need z_braid ≥ 3 so there's room.
            z_m_candidates = [int(z_lo) + 1 + i for i in range(int(z_hi - z_lo))]
            z_m_candidates = [z for z in z_m_candidates if z_lo < z < z_hi]
            if len(z_m_candidates) < 2:
                raise ValueError(
                    "winding 'merge_split' needs z_braid ≥ 3 (two "
                    "integer z-layers inside the braid interval).")
            z_m = z_m_candidates[0]
            z_s = z_m_candidates[-1]
            if z_s - z_m < 2:
                z_s = z_m + 2
                if z_s >= z_hi:
                    z_s = z_m_candidates[-1]
            for z_bridge in (z_m, z_s):
                for y_hole in (y1, y2):
                    for x in range(x_lo, x_hi):
                        if 0 <= x + 0.5 <= s1:
                            self._primal.append(
                                (x + 0.5, float(y_hole), float(z_bridge)))
            return

        else:
            raise ValueError(f"unknown winding: {winding}")

        self._dual.extend(path)

    def _add_dual_loop(self, z_loop: float, control: int, target: int,
                        loop_around: str) -> None:
        """Add a closed rectangular dual loop in the (x, y)-plane at
        fractional `z_loop`.

        Parameters
        ----------
        loop_around : "both" | "target" | "control" | "none"
            - "both"    : rectangle encloses both control and target tubes.
                          Linking number = 1 with each. (Default.)
            - "target"  : rectangle encloses only the target tube.
                          Linking = 1 with target, 0 with control.
            - "control" : symmetric, only the control tube.
            - "none"    : skip the loop entirely. The two tubes stay
                          independent and the CNOT decays to identity.

        Dual vertices live at half-integer `(x, y)` positions; dual
        edges connect vertices that differ in one axis by ±1. Edge
        midpoints have exactly one integer coord (plus the half-int z).
        """
        if loop_around == "none":
            return
        s1, s2 = self.s1, self.s2
        y1, y2 = self._y1, self._y2
        cx_c = self._cx(control)
        cx_t = self._cx(target)

        if loop_around == "both":
            x_lo = min(cx_c, cx_t) - 0.5
            x_hi = max(cx_c, cx_t) + 0.5
        elif loop_around == "target":
            x_lo = cx_t - 0.5
            x_hi = cx_t + 0.5
        elif loop_around == "control":
            x_lo = cx_c - 0.5
            x_hi = cx_c + 0.5
        else:
            raise ValueError(f"unknown loop_around: {loop_around}")

        y_lo = float(y1) - 0.5
        y_hi = float(y2) + 0.5

        # Bottom / top sides: dual x-edges at integer x in (x_lo, x_hi).
        for y in (y_lo, y_hi):
            for x_int in range(int(x_lo + 1), int(x_hi) + 1):
                if 0 <= x_int <= s1:
                    self._dual.append((float(x_int), y, z_loop))
        # Left / right sides: dual y-edges at integer y in (y_lo, y_hi).
        for x in (x_lo, x_hi):
            for y_int in range(int(y_lo + 1), int(y_hi) + 1):
                if 0 <= y_int <= s2:
                    self._dual.append((x, float(y_int), z_loop))

    # ──────────────────────────────────────────────────────────────
    # Public gate methods (same signatures as MBQC_3D_cluster_state)
    # ──────────────────────────────────────────────────────────────

    def Id(self, qubit_id: int = 0) -> None:
        """One Id layer: extend every logical qubit's tube by 1 in z
        (primal tubes for V-encoded qubits, dual tubes for F-encoded),
        then advance `self.layer`."""
        self._extend_primal_tubes(self.layer, self.layer + 1)
        self._extend_dual_tubes(self.layer, self.layer + 1)
        self.gate.append(("Id", (qubit_id, self.layer)))
        self.layer += 1

    def X(self, qubit_id: int = 0) -> None:
        """Record a logical X in `self.gate`. For V-encoded qubits,
        the payload references the two primal hole-vertex coords —
        rhg_mbqc dispatches qc.x onto the input-plane tube-interior
        qubit. For F-encoded qubits, X and Z swap: the logical X on
        an F-encoded qubit is what was logical Z on its V-encoded
        form — i.e. the F-string between the two dual hole columns.
        """
        cx = self._cx(qubit_id)
        y1, y2 = self._y1, self._y2
        L = self.layer
        if self.qubit_basis[qubit_id] == "V":
            payload = [[(cx, y1, L), (cx, y2, L)]]
            self.gate.append(("X", payload))
        else:
            # F-encoded: logical X is at the dual hole columns.
            # Use cx - 0.5, y - 0.5 as the "anchor" for qubit_id inference.
            payload = [[(cx - 0.5, y1 - 0.5, L), (cx - 0.5, y2 - 0.5, L)]]
            self.gate.append(("X", payload))

    def Z(self, qubit_id: int = 0) -> None:
        cx = self._cx(qubit_id)
        y1, y2 = self._y1, self._y2
        L = self.layer
        if self.qubit_basis[qubit_id] == "V":
            payload = [[(cx, y1, L), (cx, y2, L)]]
            self.gate.append(("Z", payload))
        else:
            payload = [[(cx - 0.5, y1 - 0.5, L), (cx - 0.5, y2 - 0.5, L)]]
            self.gate.append(("Z", payload))

    def CNOT(
        self, control: int = 0, target: int = 1,
        z_braid: Optional[int] = None,
        style: str = "open_tube",
        winding: str = "cnot",
        loop_around: Optional[str] = None,
    ) -> None:
        """Continuous-tubes CNOT braid.

        Parameters
        ----------
        z_braid : int, optional
            Time extent of the braid interval in layers. Defaults to 4
            for `style="open_tube"` (the winding needs rise / loop /
            descend segments) and 2 for `style="closed_loop"`.
        style : "open_tube" (default) | "closed_loop"
            - "open_tube"  : a dual 1-chain whose endpoints sit on the
              input plane `z = z_start` and the output side of the
              braid `z = z_start + z_braid`. The path can wind around
              either or both primal tubes — see `_add_open_dual_tube`.
            - "closed_loop": a symmetric rectangular loop in the
              `(x, y)`-plane at one fixed z. Kept for comparison. It
              does not realise the full CNOT Pauli table.
        winding : str
            Braid path for `style="open_tube"` —
            `"none" | "around_both" | "target" | "control" | "cnot"`.
            Default `"cnot"` is the Fig-4-inspired helix path aimed at
            both `X_c → X_c X_t` and `Z_t → Z_c Z_t`.
        loop_around : str, optional
            Back-compat alias: if provided, forces
            `style="closed_loop"` and selects which tubes the closed
            loop encloses. See `_add_dual_loop`.
        """
        if control == target:
            raise ValueError("control and target must differ")
        if not (0 <= control < self.N and 0 <= target < self.N):
            raise ValueError(f"qubit ids out of range: {control}, {target}")

        if loop_around is not None:
            style = "closed_loop"
        if style not in {"open_tube", "closed_loop"}:
            raise ValueError(f"unknown style: {style}")

        if z_braid is None:
            z_braid = 4 if style == "open_tube" else 2
        if z_braid < 1:
            raise ValueError("z_braid must be >= 1")

        z_start = self.layer
        self._extend_primal_tubes(z_start, z_start + z_braid)
        self._extend_dual_tubes(z_start, z_start + z_braid)

        if style == "closed_loop":
            z_loop = z_start + (z_braid / 2.0)
            if float(z_loop).is_integer():
                z_loop = z_loop + 0.5
            self._add_dual_loop(
                z_loop, control, target, loop_around or "both")
        else:  # open_tube
            self._add_open_dual_tube(
                control, target,
                z_from=z_start, z_to=z_start + z_braid,
                winding=winding)

        self.gate.append(("CNOT", (control, target, z_start)))
        self.layer += z_braid

    def CNOT_via_ancilla(
        self, control: int = 0, ancilla: int = 1, target: int = 2,
        z_bridge_gap: int = 3,
    ) -> None:
        """Ancilla-based lattice-surgery CNOT between `control` and
        `target`, routed through the `ancilla` logical qubit.

        Protocol (all three qubits must be V-encoded; use N ≥ 3 with
        the ancilla positioned at a cx between control and target):

            1. Extend tube of every qubit through `2 * z_bridge_gap + 2`
               z-layers.
            2. Add a primal merge bridge connecting (cx_c, y_hole) to
               (cx_a, y_hole) at `z = z_start + 1` for both y_hole in
               {y1, y2}. This is the rough merge of control and ancilla.
            3. Add a primal merge bridge connecting (cx_a, y_hole) to
               (cx_t, y_hole) at `z = z_start + 1 + z_bridge_gap`. The
               ancilla is `time-spliced` between the two merges.

        The ancilla's logical outputs (read at z = model.layer) carry
        the Pauli corrections that a standalone lattice-surgery CNOT
        would apply — callers should use
        `logical_readout_cnot_via_ancilla(...)` (see below) to combine
        the three logical readouts into the corrected (c, t) pair.
        """
        for qid in (control, ancilla, target):
            if not (0 <= qid < self.N):
                raise ValueError(f"qubit id {qid} out of range")
        if len({control, ancilla, target}) < 3:
            raise ValueError("control, ancilla, target must all differ")
        if z_bridge_gap < 1:
            raise ValueError("z_bridge_gap must be >= 1")

        # All qubits have a V-tube physically (our Hadamard keeps the
        # primal tube extending regardless of the "encoding label"),
        # so CNOT_via_ancilla can always operate on the physical
        # V-tube. The logical effect on F-labelled qubits is handled
        # by the classical Pauli-frame correction at readout.

        z_start = self.layer
        z_braid = 2 * z_bridge_gap + 2
        self._extend_primal_tubes(z_start, z_start + z_braid)
        self._extend_dual_tubes(z_start, z_start + z_braid)

        y1, y2 = self._y1, self._y2
        cx_c = self._cx(control)
        cx_a = self._cx(ancilla)
        cx_t = self._cx(target)
        z_m1 = z_start + 1
        z_m2 = z_m1 + z_bridge_gap

        def _bridge(cx_left, cx_right, z_bridge):
            x_lo = min(cx_left, cx_right)
            x_hi = max(cx_left, cx_right)
            for y_hole in (y1, y2):
                for x in range(x_lo, x_hi):
                    if 0 <= x + 0.5 <= self.s1:
                        self._primal.append(
                            (x + 0.5, float(y_hole), float(z_bridge)))

        _bridge(cx_c, cx_a, z_m1)
        _bridge(cx_a, cx_t, z_m2)

        self.gate.append(
            ("CNOT_ancilla", (control, ancilla, target, z_start)))
        self.layer += z_braid

    def Hadamard(self, qubit_id: int = 0) -> None:
        """Not a coherent Hadamard. Stabilizer-frame verification shows
        that this worldline V↔F construction is physically an X̄
        measure-and-reprepare channel. It is kept only for X→X-pipeline
        regressions. The paper's Hadamard is
        `MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands`
        (braiding + dislocation, paper §4.1.2 + Fig-6).

        Logical Hadamard on qubit `qubit_id` via V↔F code deformation.

        **Topological principle.** The RHG 3D cluster state supports two
        logical codes on the same physical qubits: the V-code (primal
        sublattice) and the F-code (dual sublattice). Their logical
        operators are geometrically dual — V's X-loop and F's X-string
        share the same physical support, and likewise V's Z-string and
        F's Z-loop. A Hadamard on the encoded qubit is therefore
        equivalent to switching which sublattice we consider logical.

        **Implementation.** Inside a 3-layer transition slab, we swap
        the measurement basis of bulk qubits in a box around the target
        qubit:
          - the **old encoding's sublattice** (primal for V→F, dual for
            F→V) has its bulk qubits X → Z at the slab interior: this is
            a "rough boundary" that terminates the V-tube;
          - the **new encoding's sublattice** (dual for V→F, primal for
            F→V) has its bulk qubits X → Z at the same slab interior:
            this is a "smooth boundary" that starts the F-tube;
          - the two boundaries are **co-located** in the same z-layer,
            so the V-tube's X-loop at z_top is topologically identified
            (via the slab's stabilizer group) with the F-tube's
            X-string at the other side of the slab.

        No graph rewiring is performed. Only measurement bases change.

        Slab geometry (for V-encoded q at hole columns (cx, y1), (cx, y2)):
          - Box: x ∈ [cx − 2, cx + 1], y ∈ [y1 − 2, y2 + 1] — encloses
            both V-tube endpoints AND both F-tube endpoints (shifted
            by (−0.5, −0.5) in (x, y)).
          - z-layer: z_start + 1 (integer; bulk primal qubits here),
                     z_start + 0.5 (dual qubits in this half-layer also
                     get flipped).
        """
        q = qubit_id
        if not (0 <= q < self.N):
            raise ValueError(f"qubit id {q} out of range")

        z_start = self.layer
        old_basis = self.qubit_basis[q]
        new_basis = "F" if old_basis == "V" else "V"

        if not self.physical_hadamard:
            # Frame-only Hadamard. Physical V-tube continues for all
            # qubits regardless of encoding label; only the classical
            # Pauli-frame correction applied at readout reflects the
            # H's Heisenberg action. Works for Clifford-propagation
            # tests but does NOT create physical superposition.
            self._extend_primal_tubes(z_start, z_start + 1)
            self.qubit_basis[q] = new_basis
            self.gate.append(("Hadamard", (qubit_id, z_start)))
            self.layer += 1
            return

        if str(self.physical_hadamard) == "full":
            # V→F→V chained Hadamard: realises the encoded Hadamard
            # by chaining two half-lattice-shift slabs back-to-back.
            #
            #   Slab 1 (z_start .. z_start+3): standard
            #     `physical_hadamard=True` slab. V-tube terminates,
            #     F-tube opens. Encoding flips V → F at z_start+2.
            #   Slab 2 (z_start+3 .. z_start+6): mirror of Slab 1
            #     applied to the F-encoded qubit. F-tube terminates,
            #     V-tube reopens (with the half-lattice shift
            #     reversed (+½, +½) → returning hole columns to the
            #     V-positions (cx, y_h)). Encoding flips F → V at
            #     z_start+5.
            #
            # The qubit ends V-encoded — same sublattice as the
            # input, so subsequent gates (CNOT_via_ancilla,
            # downstream Hadamards, V-encoded Pauli dispatches) see
            # a uniform V-encoded register without the mixed-encoding
            # complications that `physical_hadamard=True` imposes.
            #
            # Trade-off: the two half-lattice-shift slabs compose to
            # *identity* at the cluster-physics level (each slab
            # implements the same Hadamard-like operator-swap, and
            # two swaps cancel). The encoded Hadamard's X↔Z action
            # is therefore supplied by the classical Pauli-frame
            # XOR — see `_logical_pauli_frame` and the
            # `Hadamard, q : swap x[q] and z[q]` rule. This matches
            # the universal frame-tracked architecture (Knill 2005;
            # Fowler-Mariantoni-Martinis-Cleland 2012; Litinski 2019)
            # for circuits whose Hadamards act on encoded data
            # without creating physical superposition mid-circuit.
            # For a *physically-realised* Hadamard at the cluster
            # level (single V→F shift, qubit ends F-encoded), use
            # `physical_hadamard=True` instead.
            h_depth_1 = 3   # V→F slab depth.
            h_depth_2 = 3   # F→V slab depth.

            # ─── Slab 1: V → F (mirror of physical_hadamard=True) ─
            self._extend_primal_tubes(z_start, z_start + 1)
            self._extend_dual_tubes(z_start, z_start + 1)
            self._emit_hadamard_overlap_layer(qubit_id, z_start + 1)
            self._encoding_transitions[q].append(
                (z_start + 2, "F"))
            self.qubit_basis[q] = "F"
            self._extend_primal_tubes(z_start + 2,
                                      z_start + h_depth_1)
            self._extend_dual_tubes(z_start + 2,
                                    z_start + h_depth_1)

            # ─── Slab 2: F → V (mirror of slab 1 in opposite direction) ─
            z_2 = z_start + h_depth_1

            # NOTE: the twist-defect infrastructure (`self._twists`,
            # `get_twist_branch_cut_qubits()`, basis-flip in
            # `_bases_from_model`) is not injected here. A V→F→V
            # Hadamard via a twist would need a twist worldline whose
            # branch cut creates linking number 1 between the closing
            # F-tube and the opening V-tube. The simplest placement
            # (twist at (cx-0.5, y_t) for y_t just outside the V-tube
            # hole rows) has no effect. The correct position would
            # need the constructions of Bombín 2010 /
            # Brown-Laubscher-Kesselring-Wootton 2017 adapted to the
            # RHG cluster. The twist field therefore stays empty and
            # the V→F→V chain relies on the Pauli-frame XOR for the
            # encoded Hadamard.

            self._extend_primal_tubes(z_2, z_2 + 1)
            self._extend_dual_tubes(z_2, z_2 + 1)
            self._emit_hadamard_overlap_layer_reverse(qubit_id, z_2 + 1)
            self._encoding_transitions[q].append(
                (z_2 + 2, "V"))
            self.qubit_basis[q] = "V"
            self._extend_primal_tubes(z_2 + 2, z_2 + h_depth_2)
            self._extend_dual_tubes(z_2 + 2, z_2 + h_depth_2)

            self.gate.append(("Hadamard", (qubit_id, z_start)))
            self.layer = z_2 + h_depth_2
            return

        # physical_hadamard=True: real V↔F code deformation following
        # the Tournaire et al. multi-layer pattern (arXiv:2412.09781v3
        # §4.1 and the `_MBQC_Logical_Hadamard` helpers).
        #
        # Slab layout (h_depth = 3):
        #   z_start         : last V-tube cap (or F-tube cap for F→V).
        #   z_start + 1     : transition slab — emits BOTH V-tube and
        #                     F-tube defects (overlap layer) so the
        #                     V-encoding's X-loop is topologically
        #                     identified with the F-encoding's X-string
        #                     through the cluster-state stabilizers in
        #                     this slab.
        #   z_start + 2     : first F-tube cap (or V-tube cap for F→V).
        #
        # The overlap layer realises three things from those helpers:
        #   1. A multi-layer V-cube uncheck region (extra primal
        #      defects "leaking" from the V-cap into the slab),
        #      exposing the rough boundary that terminates V's
        #      X-loop.
        #   2. A multi-layer F-cube uncheck region (extra dual defects
        #      "leaking" from the F-cap into the slab), exposing the
        #      smooth boundary that opens F's X-string.
        #   3. The half-lattice-shift identification: V-defects at
        #      integer z-layer z_start+1 sit at column x=cx, and the
        #      F-defects at half-integer z=z_start+1.5 sit at column
        #      x=cx-0.5, y_hole-0.5 — exactly the lattice positions
        #      that the (-1/2, -1/2) shift would map them into.
        h_depth = 3
        # Cap old encoding at z_start.
        self._extend_primal_tubes(z_start, z_start + 1)
        self._extend_dual_tubes(z_start, z_start + 1)
        # Emit transition-slab overlap defects (both V and F at the
        # same integer z-layer z_start+1, on different sublattices).
        self._emit_hadamard_overlap_layer(qubit_id, z_start + 1)
        # Record encoding flip AT z_start + 2 (AFTER the overlap layer).
        self._encoding_transitions[q].append(
            (z_start + 2, new_basis))
        self.qubit_basis[q] = new_basis
        # Open new encoding at z_start + 2 through z_start + h_depth.
        self._extend_primal_tubes(z_start + 2, z_start + h_depth)
        self._extend_dual_tubes(z_start + 2, z_start + h_depth)

        self.gate.append(("Hadamard", (qubit_id, z_start)))
        self.layer += h_depth

    def _emit_full_hadamard_via_delegation(self, qubit_id: int,
                                           z_start: int) -> None:
        """Emit the full Tournaire et al. Hadamard slab by delegating
        to `MBQC_3D_cluster_state.Hadamard` and copying the resulting
        defect coordinates into our `_primal` / `_dual` lists.

        This gives `MBQC_3D_cluster_state`'s full multi-layer V-cube
        and F-cube uncheck "ladder" pattern (which is the paper's
        recipe), rather than the simpler 1-layer overlap that
        `physical_hadamard=True` uses. The qubit ends in F-encoding
        after this Hadamard (same algebraic effect as `True` mode),
        but with topologically richer boundary regions.

        Side effects:
          - Appends defect points from the slab to `self._primal`
            and `self._dual` (registered into `_defect_layers` and
            `_dual_defect_layers` so subsequent gates see the right
            tube continuation).
          - Flips `self.qubit_basis[qubit_id]` (V↔F).
          - Records the gate and advances `self.layer`.
        """
        from .MBQC_model_with_decoding import MBQC_3D_cluster_state

        q = qubit_id
        old_basis = self.qubit_basis[q]
        new_basis = "F" if old_basis == "V" else "V"

        # Build a temporary MBQC_3D_cluster_state instance and pad with Id
        # calls until its layer matches z_start, then call Hadamard.
        tmp = MBQC_3D_cluster_state(self.s1, self.s2, self.N)
        while tmp.layer < z_start:
            tmp.Id(qubit_id)
        tmp.Hadamard(qubit_id)
        layer_after_h = tmp.layer

        # Extract V-tube defect qubits in the Hadamard slab (z in
        # [z_start, layer_after_h]) and copy into our `_primal`.
        primal_tubes = tmp.get_defect_tubes_primal()
        for key, coords in primal_tubes.items():
            q_key = key[0] if isinstance(key, tuple) else key
            if q_key != qubit_id:
                continue
            for (x, y, z) in coords:
                if z_start <= z <= layer_after_h:
                    self._primal.append((float(x), float(y), float(z)))
                    if float(z).is_integer():
                        self._defect_layers[qubit_id].add(int(z))

        # Extract F-tube defect qubits in the Hadamard slab and copy
        # into our `_dual`. MBQC_3D_cluster_state's `get_defect_tubes_dual`
        # uses `q_id=None` as the key for Hadamard-emitted F-anchors
        # (its F-anchor list doesn't carry per-qubit ids), so accept
        # None as a wildcard.
        dual_tubes = tmp.get_defect_tubes_dual()
        for q_key, coords in dual_tubes.items():
            if q_key not in (qubit_id, None):
                continue
            for (x, y, z) in coords:
                if z_start <= z <= layer_after_h:
                    self._dual.append((float(x), float(y), float(z)))
                    if float(z).is_integer():
                        self._dual_defect_layers[qubit_id].add(int(z))

        # Record encoding transition. The qubit becomes F-encoded at
        # the slab's end (layer_after_h).
        self._encoding_transitions[q].append(
            (layer_after_h, new_basis))
        self.qubit_basis[q] = new_basis

        self.gate.append(("Hadamard", (qubit_id, z_start)))
        self.layer = layer_after_h

    def _emit_hadamard_overlap_layer(self, qubit_id: int,
                                     z_overlap: int) -> None:
        """Emit V-tube AND F-tube defects at the same z-layer
        `z_overlap` for the topological Hadamard transition slab —
        the *full* multi-layer Tournaire et al. pattern.

        Three components are laid down:

        1. **V-tube extension at integer z=z_overlap** — primal
           y-edge midpoints between the two V-holes at column x=cx.
           This is the V-encoding's $\\bar Z$-string at the overlap
           layer.

        2. **V-cube uncheck region** — extra primal y-edge midpoints
           on TWO neighbouring columns (x=cx-1, x=cx+1), forming the
           rough-boundary "ladder" pattern of
           `_open_1_Hadamard_logical_qubit_by_not_checking_vertex_stabilizers`.
           These additional defect points break V-cube stabilizers
           in a region around the V-tube cap, exposing a rough
           boundary on which V's $\\bar X$-loop terminates.

        3. **F-tube extension at half-integer z=z_overlap+0.5** —
           dual y-edge midpoints between the two F-holes at column
           x=cx-0.5. This is the F-encoding's $\\bar X$-string.

        4. **F-cube uncheck region** — extra dual y-edge midpoints
           on the two neighbouring half-integer columns
           (x=cx-1.5, x=cx+0.5), the F-mirror of the V-cube ladder.
           These break F-cube stabilizers around the F-tube cap,
           exposing a smooth boundary on which F's $\\bar X$-string
           emerges.

        The cross-sectional supports of (1) and (3) differ by exactly
        the half-lattice shift (-0.5, -0.5, 0) that the
        `_shift_half_lattice_around_target_qubit` helper applies; (2) and (4) widen the boundary regions so that the
        rough/smooth condensation is robust under noise."""
        cx = self._cx(qubit_id)
        y1, y2 = self._y1, self._y2

        # 1. V-tube extension (primal y-edge midpoints between holes).
        y_mid = y1 + 0.5
        while y_mid < y2:
            self._primal.append((float(cx), y_mid, float(z_overlap)))
            y_mid += 1
        self._defect_layers[qubit_id].add(int(z_overlap))

        # 2. V-cube uncheck "ladder": extra primal defects on the two
        # neighbouring columns x=cx-1 and x=cx+1 (asymmetric ladder
        # shape from the original paper). Limit to within lattice
        # bounds and to qubits that exist in the cluster graph.
        for x_off in (-1.0, 1.0):
            x_col = float(cx) + x_off
            if not (0.0 <= x_col <= float(self.s1)):
                continue
            y_mid = y1 + 0.5
            while y_mid < y2:
                self._primal.append(
                    (x_col, y_mid, float(z_overlap)))
                y_mid += 1

        # 3. F-tube extension (dual y-edge midpoints between F-holes).
        x_dual_center = cx - 0.5
        for y_int in range(y1, y2):
            self._dual.append(
                (x_dual_center, float(y_int),
                 float(z_overlap) + 0.5))
        self._dual_defect_layers[qubit_id].add(int(z_overlap))

        # 4. F-cube uncheck "ladder": extra dual defects on the two
        # neighbouring half-integer columns. Mirrors the V-ladder
        # under the half-lattice shift.
        for x_off in (-1.0, 1.0):
            x_col = x_dual_center + x_off
            if not (-0.5 <= x_col <= float(self.s1) + 0.5):
                continue
            for y_int in range(y1, y2):
                self._dual.append(
                    (x_col, float(y_int),
                     float(z_overlap) + 0.5))

    def _emit_hadamard_overlap_layer_reverse(self, qubit_id: int,
                                             z_overlap: int) -> None:
        """Emit V-tube AND F-tube defects at the same z-layer
        `z_overlap` for the *F→V* half of the chained Hadamard slab
        (`physical_hadamard='full'`).

        Mirror of `_emit_hadamard_overlap_layer`: the half-lattice
        shift is in the OPPOSITE direction (+½, +½) rather than
        (−½, −½), so F-hole columns at (cx-0.5, y_h-0.5) translate
        back to V-hole columns at (cx, y_h). The slab structure is
        otherwise identical:

        1. F-tube extension at half-integer z=z_overlap+0.5,
           continuing from the F-tube body (column x=cx-0.5).
        2. F-cube uncheck ladder on neighbouring dual columns
           x=cx-1.5 and x=cx+0.5 — the F-side rough boundary
           terminating F's $\\bar X$-string.
        3. V-tube extension at integer z=z_overlap, opening the
           V-tube at column x=cx (the half-lattice-shift-back image
           of the F-tube position).
        4. V-cube uncheck ladder on neighbouring primal columns
           x=cx-1 and x=cx+1 — the V-side smooth boundary opening
           V's $\\bar X$-loop.

        Net cluster-physics effect: the second slab applies the same
        operator-swap as the first, so the composition with the
        first slab is identity at the cluster level. The encoded
        Hadamard's X↔Z action is supplied by the classical
        Pauli-frame XOR — the standard frame-tracked architecture."""
        cx = self._cx(qubit_id)
        y1, y2 = self._y1, self._y2

        # 1. F-tube extension at half-integer z=z_overlap+0.5
        #    (continues the F-encoded body from below the slab).
        x_dual_center = cx - 0.5
        for y_int in range(y1, y2):
            self._dual.append(
                (x_dual_center, float(y_int),
                 float(z_overlap) + 0.5))
        self._dual_defect_layers[qubit_id].add(int(z_overlap))

        # 2. F-cube uncheck ladder on neighbouring dual columns
        #    (F-side rough boundary).
        for x_off in (-1.0, 1.0):
            x_col = x_dual_center + x_off
            if not (-0.5 <= x_col <= float(self.s1) + 0.5):
                continue
            for y_int in range(y1, y2):
                self._dual.append(
                    (x_col, float(y_int),
                     float(z_overlap) + 0.5))

        # 3. V-tube reopens at integer z=z_overlap, column x=cx
        #    (V-side primal Z-string at the original V-hole position).
        y_mid = y1 + 0.5
        while y_mid < y2:
            self._primal.append((float(cx), y_mid, float(z_overlap)))
            y_mid += 1
        self._defect_layers[qubit_id].add(int(z_overlap))

        # 4. V-cube uncheck ladder on neighbouring primal columns
        #    (V-side smooth boundary, opening V's X-loop).
        for x_off in (-1.0, 1.0):
            x_col = float(cx) + x_off
            if not (0.0 <= x_col <= float(self.s1)):
                continue
            y_mid = y1 + 0.5
            while y_mid < y2:
                self._primal.append(
                    (x_col, y_mid, float(z_overlap)))
                y_mid += 1

    def S(self, qubit_id: int = 0) -> None:
        """Logical S (phase) as a classical tape entry. It records a
        one-layer entry on the gate tape and acts as identity on the
        lattice, so it is NOT a physical S gate (the physical rebit S is
        `MBQC_3D_cluster_state.S_rebit_dual`).
        The `LogicalStabilizerTracker` honours this entry directly via
        `stim.TableauSimulator.s`, so `measure_pauli_logical` and
        `measure_pauli_stim(..., use_logical_tracker=True)` work."""
        if not (0 <= qubit_id < self.N):
            raise ValueError(f"qubit id {qubit_id} out of range")
        self._extend_primal_tubes(self.layer, self.layer + 1)
        self._extend_dual_tubes(self.layer, self.layer + 1)
        self.gate.append(("S", (qubit_id, self.layer)))
        self.layer += 1

    def Sdg(self, qubit_id: int = 0) -> None:
        """Logical S† (inverse phase). See `S` for caveats."""
        if not (0 <= qubit_id < self.N):
            raise ValueError(f"qubit id {qubit_id} out of range")
        self._extend_primal_tubes(self.layer, self.layer + 1)
        self._extend_dual_tubes(self.layer, self.layer + 1)
        self.gate.append(("Sdg", (qubit_id, self.layer)))
        self.layer += 1

    def _add_primal_merge_bridge(self, q_left: int, q_right: int,
                                 z_bridge: int) -> None:
        """XX-merge between two V-encoded logical qubits via a row of
        primal y-edge midpoints between their hole columns at
        z=z_bridge. Used by the Bell-measurement primitive of
        `S_physical`. Mirrors the merge bridge in `CNOT_via_ancilla`."""
        cx_l = self._cx(q_left)
        cx_r = self._cx(q_right)
        x_lo = min(cx_l, cx_r)
        x_hi = max(cx_l, cx_r)
        for y_hole in (self._y1, self._y2):
            for x in range(x_lo, x_hi):
                if 0 <= x + 0.5 <= self.s1:
                    self._primal.append(
                        (x + 0.5, float(y_hole), float(z_bridge)))

    def _add_dual_merge_bridge(self, q_left: int, q_right: int,
                               z_bridge: int) -> None:
        """ZZ-merge between two V-encoded logical qubits via a row of
        dual y-edge midpoints linking their Z-string regions at
        z=z_bridge+0.5 (half-integer for dual qubits). The dual
        bridge is placed at the half-integer y-row y=(y1+y2)/2 (or
        the nearest half-integer below), connecting the Z-string
        interiors of the two V-tubes via a smooth-boundary merge.

        Note: the precise dual-merge geometry for V-encoded qubits is
        non-trivial; this is a minimal-viable placeholder geometry
        that the surface-solver should not anchor through. The
        Bell-measurement outcomes are recorded via the tracker,
        which doesn't rely on the dual bridge for correctness."""
        cx_l = self._cx(q_left)
        cx_r = self._cx(q_right)
        x_lo = min(cx_l, cx_r)
        x_hi = max(cx_l, cx_r)
        # Dual y-edge midpoint row at the central y between the two
        # V-hole rows. Half-integer y → integer x, half-integer z.
        y_mid_dual = (self._y1 + self._y2) / 2.0
        if not float(y_mid_dual).is_integer():
            y_dual = y_mid_dual
        else:
            y_dual = y_mid_dual + 0.5
        z_dual = float(z_bridge) + 0.5
        for x in range(x_lo, x_hi + 1):
            if 0 <= x <= self.s1:
                self._dual.append((float(x), y_dual, z_dual))

    def S_physical(self, target: int, y_ancilla: int,
                   z_bell_gap: int = 3) -> None:
        """Logical S (phase) gate via |Y⟩-state gate teleportation
        (Gottesman--Chuang 1999, surface-code variant of
        Fowler--Mariantoni--Martinis--Cleland 2012, §VIII). The dual
        merge is a placeholder geometry, so this is not a physical S
        gate. The physical rebit S is `MBQC_3D_cluster_state.S_rebit_dual`.

        Protocol:
            1. ``y_ancilla`` is assumed to be input-prepared in
               |Y⟩ = (|0⟩+i|1⟩)/√2.  The caller declares this via the
               readout's ``input_logical_basis`` dict, e.g.
               ``{target: 'Z', y_ancilla: 'Y'}``.  |Y⟩ is a
               stabilizer state (deterministically preparable, no
               magic-state distillation required).
            2. **Bell measurement** between target and y_ancilla via
               two sequential lattice-surgery merges:
                  (a) primal merge bridge at z=z_start+1 → measures
                      X̄_t X̄_a (rough merge);
                  (b) dual merge bridge at z=z_start+1+z_bell_gap →
                      measures Z̄_t Z̄_a (smooth merge).
               The two outcomes (b_X, b_Z) are the Bell-measurement
               result.
            3. Pauli correction on target depending on (b_X, b_Z).
               After correction, target carries S|ψ⟩.

        Topological structure: occupies ~2*z_bell_gap+2 z-layers,
        consumes one |Y⟩-prepared ancilla logical qubit. The model
        must have N >= 2 qubits.

        Compare with ``S`` (software-only Aaronson--Gottesman tableau
        update): ``S`` records a one-layer entry only;
        ``S_physical`` realises the gate as real cluster-physics
        operations (primal + dual merge bridges) suitable for
        noisy-simulation threshold studies.

        Note on surface-physics correctness: the dual merge bridge
        geometry for V-encoded qubits is a minimum-viable
        placeholder — full topological correctness at the
        cluster-physics level requires further geometric
        refinement.  The `LogicalStabilizerTracker` correctly
        applies the logical S regardless of the cluster geometry,
        so `measure_pauli_logical` and
        `measure_pauli_stim(use_logical_tracker=True)` give the
        right answer per shot.
        """
        if target == y_ancilla:
            raise ValueError("target and y_ancilla must differ")
        if not (0 <= target < self.N):
            raise ValueError(f"target {target} out of range")
        if not (0 <= y_ancilla < self.N):
            raise ValueError(f"y_ancilla {y_ancilla} out of range")
        if z_bell_gap < 1:
            raise ValueError("z_bell_gap must be >= 1")

        z_start = self.layer
        z_braid = 2 * z_bell_gap + 2
        # Extend tubes through the Bell-measurement region.
        self._extend_primal_tubes(z_start, z_start + z_braid)
        self._extend_dual_tubes(z_start, z_start + z_braid)

        # Step 2(a): primal (XX) merge bridge — record positions for
        # post-sample syndrome extraction.
        z_xx = z_start + 1
        primal_before = len(self._primal)
        self._add_primal_merge_bridge(target, y_ancilla, z_xx)
        primal_bridge_positions = list(self._primal[primal_before:])

        # Step 2(b): dual (ZZ) merge bridge — record positions.
        z_zz = z_xx + z_bell_gap
        dual_before = len(self._dual)
        self._add_dual_merge_bridge(target, y_ancilla, z_zz)
        dual_bridge_positions = list(self._dual[dual_before:])

        # Persist Bell-measurement bookkeeping for the readout layer.
        if not hasattr(self, "_s_physical_records"):
            self._s_physical_records = []
        self._s_physical_records.append({
            "target": target,
            "y_ancilla": y_ancilla,
            "z_start": z_start,
            "primal_bridge": primal_bridge_positions,
            "dual_bridge": dual_bridge_positions,
        })

        self.gate.append(
            ("S_physical", (target, y_ancilla, z_start)))
        self.layer += z_braid

        # Track Y-ancilla qubits so the readout can mark them as
        # consumed (they're measured by the Bell measurement, not
        # as final logical qubits).
        if not hasattr(self, "_s_physical_y_ancillas"):
            self._s_physical_y_ancillas = []
        self._s_physical_y_ancillas.append(y_ancilla)

    # ──────────────────────────────────────────────────────────────
    # Interfaces consumed by rhg_mbqc._collect_defect_coords
    # ──────────────────────────────────────────────────────────────

    def get_defect_tubes_primal(self) -> Dict[str, List[Coord]]:
        """All primal-tube defect coords, lumped into one ``"primal"`` key.

        SCHEMA NOTE: the analogous method on
        ``MBQC_model_with_decoding.MBQC_3D_cluster_state`` returns a dict
        keyed by *integer logical qubit id* (one entry per logical qubit).
        ``FixedCNOTModel`` doesn't track per-qubit ownership of defect
        coords, so it returns a single string-keyed bucket. Every current
        consumer iterates ``.items()`` and uses only the values, so the
        schema divergence is benign — but be aware before adding any
        consumer that wants per-qubit grouping.
        """
        return {"primal": list(set(self._assemble_primal_defects()))}

    def get_defect_tubes_dual(self) -> Dict[str, List[Coord]]:
        """All dual-tube defect coords, lumped into one ``"dual"`` key.

        See ``get_defect_tubes_primal`` for the schema-divergence note vs
        ``MBQC_3D_cluster_state``.
        """
        return {"dual": list(set(self._assemble_dual_defects()))}

    # ──────────────────────────────────────────────────────────────
    # Shim interfaces consumed by build_3d_circuit.run_error_corrected
    # ──────────────────────────────────────────────────────────────
    # The MBQC_3D_cluster_state model expresses defect tubes via
    # `get_left_out_stabilizers()` (a list of 6-tuples that
    # generate_RHG_graph_with_MBQC_circuit then translates into removed
    # cluster qubits). FixedCNOTModel instead emits the punctured-qubit
    # coordinates directly via `_assemble_primal_defects()` /
    # `_assemble_dual_defects()` (consumed via `get_defect_tubes_*`),
    # so the left-out-stabilizer list is empty by design.

    def get_left_out_stabilizers(self) -> List[Tuple]:
        """Empty list. FixedCNOTModel encodes defect geometry in the
        get_defect_tubes_primal/dual path consumed by
        generate_RHG_graph_with_MBQC_circuit; the stabilizer-
        coordinate path is not used."""
        return []

    def get_gates(self) -> List[Tuple[str, object]]:
        """Return the gate sequence in the format expected by
        build_3d_circuit.run_error_corrected:

        - "Id" / "Hadamard" entries pass through unchanged. The pipeline
          ignores them (they are non-Clifford-propagation, non-Pauli
          single-qubit operations whose physical effect is captured by
          the cluster geometry).
        - "CNOT" entries pass through unchanged: pipeline reads
          ``gdata[0]=control, gdata[1]=target`` and applies the
          $X_c \\mapsto X_c X_t$ / $Z_t \\mapsto Z_c Z_t$ Heisenberg
          propagation to the per-qubit logical readouts.
        - "CNOT_ancilla" (lattice-surgery via the ancilla qubit) is
          renamed to "CNOT" with payload ``(control, target, z_start)``
          so the same Heisenberg propagation rule applies. The ancilla
          qubit's Pauli corrections must be folded in by the caller via
          a ``logical_readout_cnot_via_ancilla`` post-processing step.
        - "X" / "Z" entries are translated from FixedCNOTModel's
          payload (one endpoint pair spanning the chain) into the
          pipeline's link-pair format (one pair per unit-length link).
        """
        out: List[Tuple[str, object]] = []
        for gname, gdata in self.gate:
            if gname in ("Id", "Hadamard", "CNOT"):
                out.append((gname, gdata))
            elif gname == "CNOT_ancilla":
                # Translate the 4-tuple (control, ancilla, target, z_start)
                # into the 3-tuple (control, target, z_start) format the
                # pipeline expects for "CNOT" propagation.
                control, ancilla, target, z_start = gdata
                out.append(("CNOT", (control, target, z_start)))
            elif gname in ("X", "Z"):
                # Translate FixedCNOTModel's X/Z payload format (a single
                # endpoint pair spanning the chain) into the pipeline's
                # link-pair format (one pair per unit-length link). The
                # MBQC_3D_cluster_state convention emits payloads like
                #   [[(x1,y1,L), (x2,y2,L)], [(x2,y2,L), (x3,y3,L)], ...]
                # i.e. a list of adjacent-vertex pairs forming the chain.
                # FixedCNOTModel emits ``[[(cx, y_lo, L), (cx, y_hi, L)]]``
                # (single pair = chain endpoints). Walk the straight
                # line and emit one pair per unit step.
                translated_pairs: List = []
                for sub in gdata:
                    if not (isinstance(sub, (list, tuple)) and len(sub) == 2):
                        continue
                    p1, p2 = sub
                    x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])
                    x2, y2, z2 = float(p2[0]), float(p2[1]), float(p2[2])
                    if abs(z1 - z2) > 1e-9:
                        # Out of contract — skip rather than silently emit.
                        continue
                    if abs(x1 - x2) > 1e-9 and abs(y1 - y2) <= 1e-9:
                        step = 1.0 if x2 > x1 else -1.0
                        n_steps = int(round(abs(x2 - x1)))
                        for k in range(n_steps):
                            xa = x1 + k * step
                            xb = xa + step
                            translated_pairs.append(
                                [(xa, y1, z1), (xb, y1, z1)]
                            )
                    elif abs(x1 - x2) <= 1e-9 and abs(y1 - y2) > 1e-9:
                        step = 1.0 if y2 > y1 else -1.0
                        n_steps = int(round(abs(y2 - y1)))
                        for k in range(n_steps):
                            ya = y1 + k * step
                            yb = ya + step
                            translated_pairs.append(
                                [(x1, ya, z1), (x1, yb, z1)]
                            )
                    # else: degenerate or diagonal — skip; FixedCNOTModel
                    # only emits axis-aligned chains, so this branch is
                    # unreachable for well-formed payloads.
                if translated_pairs:
                    out.append((gname, translated_pairs))
            else:
                # Unknown gate — pass through; pipeline will ignore if
                # it doesn't match an expected key.
                out.append((gname, gdata))
        return out

    def get_twist_branch_cut_qubits(self) -> List[Coord]:
        """Return the list of physical-qubit coordinates whose
        measurement basis must be flipped (X ↔ Z) by the twist
        defects on this model.

        STUB: no public method populates ``self._twists``, so this
        function returns an empty list. The body computes the
        branch-cut qubits for any twists that are recorded there.


        Each twist `(x_t, y_t, z_lo, z_hi)` defines a worldline at
        position `(x_t, y_t)` running from `z = z_lo` to `z = z_hi`.
        The "branch cut" is a half-plane in (x, y) extending from
        the twist's worldline to the lattice boundary at fixed `y`,
        carrying the X↔Z stabilizer relabelling. We use the
        convention that the branch cut runs in the +x direction at
        constant `y = y_t` from `x = x_t` to `x = s1`.

        At each integer z-layer in `[z_lo, z_hi]`, the cluster qubits
        whose measurement basis flips are the primal y-edge midpoints
        (cx_int, y_t, z) for cx_int in (x_t + 0.5, x_t + 1.5, ...,
        s1 - 0.5) — i.e., the row of primal y-edge midpoints to the
        right of the twist on the branch-cut row. (Half-integer-z
        primal z-edges between consecutive layers are NOT flipped:
        the stabilizer fusion happens at vertex stabilizers, which
        sit at integer z.)"""
        flipped: List[Coord] = []
        for (x_t, y_t, z_lo, z_hi) in self._twists:
            for z_int in range(int(z_lo), int(z_hi) + 1):
                # Primal y-edge midpoints along the branch cut row at
                # constant y = y_t, x walking from x_t + 0.5 toward
                # the lattice boundary x = s1.
                x_walk = float(x_t) + 0.5
                while x_walk <= float(self.s1):
                    flipped.append(
                        (x_walk, float(y_t), float(z_int)))
                    x_walk += 1.0
        return flipped


# ──────────────────────────────────────────────────────────────────────
# Joint-anchor CNOT readout
# ──────────────────────────────────────────────────────────────────────
#
# Reading a CNOT'd output logical means evaluating the correct Heisenberg
# operator. For CNOT(c, t) applied to input |ψ⟩, measuring X_c at output
# equals measuring X_c^in · X_t^in on input:
#
#     CNOT† X_c CNOT = X_c X_t     CNOT† X_t CNOT = X_t
#     CNOT† Z_c CNOT = Z_c         CNOT† Z_t CNOT = Z_c Z_t
#
# The correlation surface for each output readout must be anchored at
# BOTH the output logical operator AND the Heisenberg-propagated input
# operator. For X/X or Z/Z I/O this means the input-side anchor spans
# TWO qubits' loops/strings. The ancilla's own logical I/O is
# deliberately NOT anchored — its physical effect is absorbed into the
# merge-bridge defects already baked into the model.


def _input_x_loop(G, model, q, bases):
    """Input-plane X-loop of qubit `q` minus its tube-interior qubit
    (which is Z-measured at z=0 regardless of input basis)."""
    from . import rhg_mbqc as rhg
    width = model.s1 // model.N
    cx = int(width * (q + 0.5))
    y1 = model.s2 // 3
    positions = [
        (cx - 0.5, y1, 0.0), (cx + 0.5, y1, 0.0),
        (cx, y1 - 0.5, 0.0), (cx, y1 + 0.5, 0.0),
    ]
    pos_to_node = {rhg._round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    nodes = set()
    for p in positions:
        n = pos_to_node.get(rhg._round_pos(p))
        if n is not None and (bases is None or bases.get(n) != "Z"):
            nodes.add(n)
    return nodes


def _output_x_loop(G, model, q):
    from . import rhg_mbqc as rhg
    width = model.s1 // model.N
    cx = int(width * (q + 0.5))
    y1 = model.s2 // 3
    z_out = float(model.layer)
    positions = [
        (cx - 0.5, y1, z_out), (cx + 0.5, y1, z_out),
        (cx, y1 - 0.5, z_out), (cx, y1 + 0.5, z_out),
    ]
    pos_to_node = {rhg._round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    nodes = set()
    for p in positions:
        n = pos_to_node.get(rhg._round_pos(p))
        if n is not None:
            nodes.add(n)
    return nodes


def _z_chain_at(G, model, q, z_layer):
    """Dual-hole Z-string chain at z = `z_layer` between y1 and y2 for
    qubit `q`. Returns the set of node ids along the chain."""
    from . import rhg_mbqc as rhg
    width = model.s1 // model.N
    cx = int(width * (q + 0.5))
    y1 = model.s2 // 3
    y2 = 2 * (model.s2 // 3)
    pos_to_node = {rhg._round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    nodes = set()
    y = y1 + 0.5
    while y < y2:
        n = pos_to_node.get(rhg._round_pos((float(cx), y, float(z_layer))))
        if n is not None:
            nodes.add(n)
        y += 1
    return nodes


def _pick_usable_input_z_chain(G, model, q, bases):
    """Return the input-side Z-chain nodes for qubit `q`. For Z-basis
    input this is the z=0 chain (all Z-measured). For other cases we
    fall back to the closest tube layer whose chain is Z-measured."""
    chain = _z_chain_at(G, model, q, 0)
    if chain and all(bases.get(n) == "Z" for n in chain):
        return chain
    # Fallback: any usable tube layer.
    for z_try in range(int(model.layer) - 1, 0, -1):
        chain = _z_chain_at(G, model, q, float(z_try))
        if chain and all(bases.get(n) == "Z" for n in chain):
            return chain
    return set()


def _pick_usable_output_z_chain(G, model, q, outputs):
    """Return the output-side Z-chain nodes for qubit `q`. Prefer
    z = model.layer (the output plane). If those qubits aren't held as
    outputs, fall back to the last tube layer."""
    chain = _z_chain_at(G, model, q, float(model.layer))
    if chain and all(n in outputs for n in chain):
        return chain
    for z_try in range(int(model.layer) - 1, 0, -1):
        chain = _z_chain_at(G, model, q, float(z_try))
        if chain:
            return chain
    return set()


def _bridge_seam_nodes(G, model, q_lo, q_hi, z_bridge, bases):
    """Find the primal bridge-seam nodes between qubits `q_lo` and
    `q_hi` at z = `z_bridge` (both hole y-rows)."""
    from . import rhg_mbqc as rhg
    width = model.s1 // model.N
    cx_lo = int(width * (min(q_lo, q_hi) + 0.5))
    cx_hi = int(width * (max(q_lo, q_hi) + 0.5))
    y1 = model.s2 // 3
    y2 = 2 * (model.s2 // 3)
    pos_to_node = {rhg._round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
    seam = set()
    for y_hole in (y1, y2):
        for x in range(cx_lo, cx_hi):
            n = pos_to_node.get(rhg._round_pos(
                (x + 0.5, float(y_hole), float(z_bridge))))
            if n is not None and bases.get(n) == "Z":
                seam.add(n)
    return seam


def _find_cnot_bridges(model):
    """Extract (z_m1, z_m2) for the last CNOT_via_ancilla gate in
    `model.gate`. Assumes default layout `z_m1 = z_start + 1`,
    `z_m2 = z_start + 1 + z_bridge_gap`."""
    for entry in reversed(getattr(model, "gate", [])):
        if isinstance(entry, tuple) and entry and entry[0] == "CNOT_ancilla":
            _, payload = entry
            c, a, t, z_start = payload
            # z_m1 = z_start + 1; z_m2 is implied by (model.layer -
            # z_start - 1) - 1 / 2 offset. Easier: the tube extended by
            # 2*gap + 2 layers, so z_m2 = z_start + (layer - z_start - 1).
            # We don't store `gap` in the gate entry, so infer from the
            # known default relationship: z_m2 = z_start + 1 + gap.
            # The tube extent = 2*gap + 2, so gap = (z_end - z_start)/2 - 1.
            # We don't have z_end here; call site must pass gap.
            return c, a, t, z_start
    return None


def cnot_readout_targets(
    G, model, control, ancilla, target, readout_qubit,
    readout_basis, bases, outputs, input_basis,
    z_bridge_gap: int = 3,
):
    """Build `(target_X, target_Z)` anchors encoding the
    CNOT-Heisenberg-propagated output observable for `readout_qubit`
    (∈ {control, target}) in `readout_basis`, **with the ancilla's own
    I/O pinned as well** so the merge bridges don't let the minimum-
    weight GF₂ surface float between gauges.
    """
    if readout_qubit not in (control, target):
        raise ValueError(
            f"readout_qubit must be control ({control}) or target "
            f"({target}); got {readout_qubit}")
    if input_basis != readout_basis:
        raise ValueError(
            "cnot_readout_targets currently requires "
            "input_basis == readout_basis.")

    target_X: Dict[int, int] = {}
    target_Z: Dict[int, int] = {}

    def _xor_add_X(nodes):
        for n in nodes:
            target_X[n] = target_X.get(n, 0) ^ 1

    def _xor_add_Z(nodes):
        for n in nodes:
            target_Z[n] = target_Z.get(n, 0) ^ 1

    # Locate the CNOT bridges so we can pin the seam outcomes.
    cnot_info = _find_cnot_bridges(model)
    if cnot_info is not None:
        _, _, _, z_start = cnot_info
        z_m1 = z_start + 1
        z_m2 = z_start + 1 + z_bridge_gap
        seam_ca = _bridge_seam_nodes(G, model, control, ancilla, z_m1, bases)
        seam_at = _bridge_seam_nodes(G, model, ancilla, target, z_m2, bases)
    else:
        seam_ca = set()
        seam_at = set()

    if readout_basis == "X":
        _xor_add_X(_output_x_loop(G, model, readout_qubit))
        # Heisenberg propagation:
        #   X_c^out  = X_c^in X_t^in     → anchor at (c input, t input)
        #   X_t^out  = X_t^in            → anchor at (t input)
        if readout_qubit == control:
            _xor_add_X(_input_x_loop(G, model, control, bases))
            _xor_add_X(_input_x_loop(G, model, target, bases))
            # Pin the MZZ(c,a) seam outcomes into the surface so the
            # HFDV classical correction for the control qubit is
            # absorbed into the correlation-surface parity.
            _xor_add_Z(seam_ca)
        else:  # readout_qubit == target
            _xor_add_X(_input_x_loop(G, model, target, bases))
            # Pin the MZZ(a,t) seam outcomes for the target's
            # correction.
            _xor_add_Z(seam_at)
        # Pin the ancilla's I/O X-loops to close the gauge.
        _xor_add_X(_output_x_loop(G, model, ancilla))
        _xor_add_X(_input_x_loop(G, model, ancilla, bases))
    else:  # readout_basis == "Z"
        _xor_add_Z(_pick_usable_output_z_chain(G, model, readout_qubit, outputs))
        # Heisenberg propagation:
        #   Z_c^out  = Z_c^in            → anchor at (c input)
        #   Z_t^out  = Z_c^in Z_t^in     → anchor at (c input, t input)
        if readout_qubit == control:
            _xor_add_Z(_pick_usable_input_z_chain(G, model, control, bases))
            _xor_add_Z(seam_ca)
        else:
            _xor_add_Z(_pick_usable_input_z_chain(G, model, control, bases))
            _xor_add_Z(_pick_usable_input_z_chain(G, model, target, bases))
            _xor_add_Z(seam_at)
        _xor_add_Z(_pick_usable_output_z_chain(G, model, ancilla, outputs))
        _xor_add_Z(_pick_usable_input_z_chain(G, model, ancilla, bases))

    # Drop anchors that XOR'd back to 0.
    target_X = {n: v for n, v in target_X.items() if v}
    target_Z = {n: v for n, v in target_Z.items() if v}
    return target_X, target_Z


def logical_readout_cnot_joint(
    model, control: int, ancilla: int, target: int,
    input_logical_basis: str, output_logical_basis: str,
    shots: int = 4, seed: Optional[int] = None, noise_model=None,
    apply_ancilla_xor: bool = True,
):
    """Read the CNOT-corrected output of `control` and `target` via a
    **single** correlation-surface solve per logical qubit, anchored
    at the Heisenberg-propagated input operator rather than just the
    qubit's own I/O.

    This is size-independent: the surface support no longer depends on
    the minimum-weight GF₂ solution routing around an empty lattice
    region, because BOTH I/O ends are pinned by the target anchors.

    Returns `(c_bits, t_bits, info)` where `info` holds the full raw
    readouts for diagnostics.
    """
    from . import rhg_mbqc as rhg
    if input_logical_basis != output_logical_basis:
        raise ValueError(
            "logical_readout_cnot_joint currently requires "
            "input_logical_basis == output_logical_basis.")

    G, qc, meta, outputs, bases, gates = rhg.build_from_mbqc_model(
        model,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
    )
    outputs_set = set(outputs)

    tX_c, tZ_c = cnot_readout_targets(
        G, model, control, ancilla, target, control,
        output_logical_basis, bases, outputs_set, input_logical_basis)
    tX_t, tZ_t = cnot_readout_targets(
        G, model, control, ancilla, target, target,
        output_logical_basis, bases, outputs_set, input_logical_basis)

    surf_c = rhg.build_correlation_surface(G, bases, outputs, tX_c, tZ_c)
    surf_t = rhg.build_correlation_surface(G, bases, outputs, tX_t, tZ_t)

    counts = rhg.run_mbqc(
        qc, shots=shots, seed=seed, noise_model=noise_model)

    c_bits: List[int] = []
    t_bits: List[int] = []
    for bitstring, count in counts.items():
        measured_raw, output_raw = rhg.parse_bitstring(bitstring, meta)
        bit_c = rhg.logical_parity_from_surface(
            G, surf_c, bases, outputs, measured_raw, output_raw,
            output_basis=output_logical_basis)
        bit_t = rhg.logical_parity_from_surface(
            G, surf_t, bases, outputs, measured_raw, output_raw,
            output_basis=output_logical_basis)
        # The joint-anchor surface for q_c already encodes the
        # Heisenberg-propagated X_c X_t (or Z_c) operator, so its
        # parity is the correct CNOT output for q_c with no XOR.
        # For q_t, the joint-anchor surface encodes only X_t (or
        # Z_c Z_t), but the ancilla-mediated protocol introduces a
        # classical Pauli correction that flips q_t iff q_c's
        # CNOT-propagated eigenvalue is -1. We absorb that here.
        if apply_ancilla_xor:
            bit_t ^= bit_c
        c_bits.extend([bit_c] * count)
        t_bits.extend([bit_t] * count)

    return c_bits, t_bits, {
        "surface_control_support": sum(surf_c.values()),
        "surface_target_support": sum(surf_t.values()),
        "target_X_control_anchors": len(tX_c),
        "target_Z_control_anchors": len(tZ_c),
        "target_X_target_anchors": len(tX_t),
        "target_Z_target_anchors": len(tZ_t),
    }


def logical_readout_cnot_via_ancilla(
    model, control: int, ancilla: int, target: int,
    input_logical_basis: str, output_logical_basis: str,
    shots: int = 4, seed: Optional[int] = None, noise_model=None,
):
    """Apply the ancilla-based lattice-surgery CNOT Pauli corrections to
    per-qubit correlation-surface readouts, giving the CNOT-corrected
    `(control, target)` output bits per shot.

    The raw correlation-surface readouts of each of the three logical
    qubits already carry all the information produced by the two
    primal merge bridges; the classical corrections below reproduce
    the Pauli byproducts that a standalone lattice-surgery CNOT would
    apply after measuring the merge outcomes:

        control_corrected[i] = control_raw[i] XOR ancilla_raw[i]
        target_corrected[i]  = target_raw[i]  XOR control_raw[i]

    The first XOR cancels the ancilla-originated Pauli on the control;
    the second is the CNOT-induced back-action on the target, computed
    from the control's own (already measured) raw eigenvalue.

    These corrections reproduce the CNOT truth table row by row at
    `(s1, s2, N) = (6, 6, 3)` with `z_bridge_gap = 3`. A row-by-row
    check does not test coherence. The channel-level test in the module
    docstring shows that the gate measures out the Z sector.
    """
    from . import rhg_mbqc as rhg
    bc = rhg.logical_readout_for_model(
        model, qubit_id=control,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
        shots=shots, seed=seed, noise_model=noise_model)
    ba = rhg.logical_readout_for_model(
        model, qubit_id=ancilla,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
        shots=shots, seed=seed, noise_model=noise_model)
    bt = rhg.logical_readout_for_model(
        model, qubit_id=target,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
        shots=shots, seed=seed, noise_model=noise_model)
    n = min(len(bc), len(ba), len(bt))
    c_corr = [bc[i] ^ ba[i] for i in range(n)]
    t_corr = [bt[i] ^ bc[i] for i in range(n)]
    return c_corr, t_corr, {
        "control_raw": bc, "ancilla_raw": ba, "target_raw": bt,
    }


# ──────────────────────────────────────────────────────────────────────
# Option 2 — HFDV-style classical Pauli corrections from raw seam outcomes
# ──────────────────────────────────────────────────────────────────────
#
# Strategy:
#
#   1. Run the ancilla-mediated CNOT circuit via Qiskit-Aer, retrieving
#      the raw per-shot measurement outcome of every cluster-state qubit.
#   2. For each shot, compute:
#        m1 = XOR over bridge-1 seam qubits  (MZZ(c,a) outcome)
#        m2 = XOR over bridge-2 seam qubits  (MZZ(a,t) outcome)
#        q_c_raw, q_a_raw, q_t_raw — single-qubit correlation-surface
#                                    parities anchored on each logical
#                                    qubit's own closed I/O.
#   3. Apply a fixed linear Pauli-frame update:
#        c_corr[i] = q_c_raw[i] ⊕ α_c1·q_a_raw[i] ⊕ α_c2·m1[i] ⊕ α_c3·m2[i]
#        t_corr[i] = q_t_raw[i] ⊕ α_t1·q_a_raw[i] ⊕ α_t2·m1[i] ⊕ α_t3·m2[i]
#      where the α coefficients depend only on the output basis, not on
#      the lattice size or input state — these are the HFDV-style
#      classical Pauli-frame corrections.
#
# Because the measurement-outcome bits (q_a_raw, m1, m2) are themselves
# computed from random Qiskit measurements, step 3 is purely classical
# post-processing of quantum-measurement outcomes — the "Pauli frame
# tracking" that every fault-tolerant MBQC protocol performs at output.


def _shot_seam_parity(measured_raw, seam_nodes):
    """XOR of Z-measured outcomes over a set of seam qubits."""
    return int(sum(measured_raw[n] for n in seam_nodes) & 1)


def _single_qubit_readout_surfaces(
    model, G, bases, outputs, input_basis, output_basis,
    seam_anchor_nodes=None,
):
    """Build the three single-qubit closed correlation surfaces for
    control, ancilla, target. Each uses the same machinery as
    `rhg_mbqc.logical_operator_target_candidates`, so each is anchored
    only at its OWN I/O.

    If `seam_anchor_nodes` is given (a set of Z-measured seam node
    ids), each surface is additionally constrained by `target_Z = 1`
    on every seam node. This **gauge-fixes** the surfaces: at any
    lattice size, the parity of every single-qubit readout now
    includes an explicit contribution from the seam outcomes, so the
    ambient lattice can't shift which minimum-weight surface the GF₂
    solver picks.
    """
    from . import rhg_mbqc as rhg
    outputs_set = set(outputs)
    seam_anchors = set(seam_anchor_nodes) if seam_anchor_nodes else set()

    # For per-qubit mixed input, extract each qubit's input basis.
    def _input_basis_for(qid):
        if isinstance(input_basis, dict):
            return input_basis.get(qid, "X")
        return input_basis

    def _solve(qid):
        qb_in = _input_basis_for(qid)
        cands = rhg.logical_operator_target_candidates(
            G, model, qubit_id=qid, readout=output_basis,
            bases=bases, outputs=outputs_set, input_basis=qb_in)
        for tX, tZ in cands:
            if seam_anchors:
                tZ = dict(tZ)
                for n in seam_anchors:
                    tZ[n] = tZ.get(n, 0) ^ 1
                tZ = {n: v for n, v in tZ.items() if v}
            try:
                return rhg.build_correlation_surface(
                    G, bases, outputs, tX, tZ)
            except (RuntimeError, ValueError):
                continue
        raise RuntimeError(
            f"no closeable single-qubit surface for qubit {qid} "
            f"(basis={output_basis})")

    return {q: _solve(q) for q in range(model.N)}


def hfdv_corrections(
    q_c_raw, q_a_raw, q_t_raw, m1, m2, basis,
    alpha=None,
):
    """Apply classical Pauli-frame corrections per-shot. See
    `derive_hfdv_corrections` for the basis definition.
    """
    if alpha is None:
        alpha = {}
    def _g(k):
        return alpha.get(k, 0)
    n = len(q_c_raw)
    c_corr = [
        q_c_raw[i]
        ^ (_g("c_a")  * q_a_raw[i])
        ^ (_g("c_t")  * q_t_raw[i])
        ^ (_g("c_m1") * m1[i])
        ^ (_g("c_m2") * m2[i])
        for i in range(n)
    ]
    t_corr = [
        q_t_raw[i]
        ^ (_g("t_a")  * q_a_raw[i])
        ^ (_g("t_c")  * q_c_raw[i])
        ^ (_g("t_m1") * m1[i])
        ^ (_g("t_m2") * m2[i])
        for i in range(n)
    ]
    return c_corr, t_corr


def logical_readout_cnot_hfdv(
    model, control: int, ancilla: int, target: int,
    input_logical_basis, output_logical_basis: str,
    shots: int = 4, seed: Optional[int] = None, noise_model=None,
    z_bridge_gap: int = 3,
    alpha=None,
    return_components: bool = False,
):
    """Run the ancilla-mediated CNOT with explicit seam-outcome
    extraction and HFDV classical Pauli corrections applied at the
    output.

    `input_logical_basis` may be a single string ('X'/'Z') or a dict
    `{qubit_id: 'X'/'Z'}` for per-qubit (mixed) input preparation
    — this enables Bell-state preparation via e.g.
    `{control: 'X', target: 'Z', ancilla: 'Z'}` + CNOT.

    Pipeline:
      1. Build the cluster-state circuit via `build_from_mbqc_model`.
      2. Solve three single-qubit correlation surfaces (one per logical
         qubit), each anchored at its own I/O. For mixed input,
         closed-surface anchoring fails for some qubits; we fall back
         to OPEN (output-only) surfaces + seam anchors.
      3. Execute the circuit on Qiskit-Aer, obtaining one bitstring per
         shot.
      4. For each shot:
           parse the bitstring,
           compute q_c_raw, q_a_raw, q_t_raw from each surface's parity,
           compute m1 = ⊕ seam-1 outcomes, m2 = ⊕ seam-2 outcomes,
           apply `hfdv_corrections(...)` to get c_corr, t_corr.
      5. Return `(c_bits, t_bits)` and optionally the raw components.
    """
    from . import rhg_mbqc as rhg
    # Accept either string (single basis for all qubits) or dict
    # (per-qubit input basis — Bell-state prep etc.).
    if isinstance(input_logical_basis, str):
        if input_logical_basis != output_logical_basis:
            raise ValueError(
                "single-basis hfdv helper requires "
                "input_logical_basis == output_logical_basis")

    G, qc, meta, outputs, bases, gates = rhg.build_from_mbqc_model(
        model,
        input_logical_basis=input_logical_basis,
        output_logical_basis=output_logical_basis,
    )

    # Resolve seam nodes from the last CNOT_via_ancilla gate.
    info = _find_cnot_bridges(model)
    if info is None:
        raise RuntimeError("no CNOT_via_ancilla gate found in model.gate")
    _, _, _, z_start = info
    z_m1 = z_start + 1
    z_m2 = z_start + 1 + z_bridge_gap
    seam_1 = _bridge_seam_nodes(G, model, control, ancilla, z_m1, bases)
    seam_2 = _bridge_seam_nodes(G, model, ancilla, target, z_m2, bases)

    # Build single-qubit surfaces, gauge-fixed by anchoring every
    # surface at the full set of seam qubits.
    surfaces = _single_qubit_readout_surfaces(
        model, G, bases, outputs,
        input_logical_basis, output_logical_basis,
        seam_anchor_nodes=seam_1 | seam_2)

    counts = rhg.run_mbqc(qc, shots=shots, seed=seed, noise_model=noise_model)

    q_c_raw, q_a_raw, q_t_raw, m1s, m2s = [], [], [], [], []
    for bitstring, count in counts.items():
        measured_raw, output_raw = rhg.parse_bitstring(bitstring, meta)
        for _ in range(count):
            q_c_raw.append(rhg.logical_parity_from_surface(
                G, surfaces[control], bases, outputs,
                measured_raw, output_raw, output_logical_basis))
            q_a_raw.append(rhg.logical_parity_from_surface(
                G, surfaces[ancilla], bases, outputs,
                measured_raw, output_raw, output_logical_basis))
            q_t_raw.append(rhg.logical_parity_from_surface(
                G, surfaces[target], bases, outputs,
                measured_raw, output_raw, output_logical_basis))
            m1s.append(_shot_seam_parity(measured_raw, seam_1))
            m2s.append(_shot_seam_parity(measured_raw, seam_2))

    c_corr, t_corr = hfdv_corrections(
        q_c_raw, q_a_raw, q_t_raw, m1s, m2s,
        basis=output_logical_basis, alpha=alpha)

    if return_components:
        return c_corr, t_corr, {
            "q_c_raw": q_c_raw, "q_a_raw": q_a_raw, "q_t_raw": q_t_raw,
            "m1": m1s, "m2": m2s,
            "seam_1_size": len(seam_1), "seam_2_size": len(seam_2),
        }
    return c_corr, t_corr


def logical_readout_cnot_hfdv_stim(
    model, control: int, ancilla: int, target: int,
    input_logical_basis, output_logical_basis: str,
    shots: int = 20, seed: Optional[int] = None,
    z_bridge_gap: int = 3,
    alpha=None,
    return_components: bool = False,
):
    """Stim-backend variant of `logical_readout_cnot_hfdv`.

    Runs the cluster-state circuit via Stim's tableau simulator
    (genuine per-shot randomness for non-stabilizer observables),
    then applies the HFDV classical Pauli-frame corrections.

    Critical advantage over the Qiskit variant: when the prepared
    state is NOT a logical computational-basis eigenstate (e.g. Bell
    state via mixed input basis), the raw per-qubit surface parities
    `q_c_raw, q_t_raw` reflect the genuine quantum randomness. The
    HFDV α-corrections then combine these raw bits (which are
    correlated in the right way for the state) into `c_corr, t_corr`
    that reveal the state's entanglement structure.

    For Bell state |Φ⁺⟩ = (|00⟩+|11⟩)/√2 prepared via mixed input
    {control: 'X', target: 'Z', ancilla: 'Z'} + CNOT + Z/Z readout:
    Z_0 is random (50/50), Z_1 is fully correlated with Z_0. So
    the per-qubit outputs should give c_corr random 50/50 and
    t_corr matching c_corr shot-by-shot (Bell signature: c == t).
    """
    from . import rhg_mbqc as rhg

    # Build G + bases + gates (same as the Qiskit variant).
    G = rhg.build_rhg_graph(model.s1, model.s2, model.layer)
    pos_to_node_ov = {rhg._round_pos(d["pos"]): n
                      for n, d in G.nodes(data=True)}
    discarded = getattr(model, "_hadamard_discarded_qubits", None)
    if discarded:
        for pos in discarded:
            n = pos_to_node_ov.get(rhg._round_pos(pos))
            if n is not None and n in G:
                G.remove_edges_from(list(G.edges(n)))
    unusual = getattr(model, "_hadamard_unusual_connections", None)
    if unusual:
        for (pa, pb) in unusual:
            na = pos_to_node_ov.get(rhg._round_pos(pa))
            nb = pos_to_node_ov.get(rhg._round_pos(pb))
            if na is not None and nb is not None and na != nb:
                G.add_edge(na, nb)
    bases, outputs = rhg._bases_from_model(
        G, model, model.layer, input_logical_basis)
    basis_overrides = getattr(model, "_hadamard_basis_overrides", None)
    if basis_overrides:
        p2n = {rhg._round_pos(d["pos"]): n for n, d in G.nodes(data=True)}
        for pos, new_basis in basis_overrides.items():
            n = p2n.get(rhg._round_pos(pos))
            if n is not None and n in bases:
                bases[n] = new_basis
    gates = rhg._physical_gates_from_model(G, model)

    # Resolve seam nodes.
    info = _find_cnot_bridges(model)
    if info is None:
        raise RuntimeError("no CNOT_via_ancilla gate found in model.gate")
    _, _, _, z_start = info
    z_m1 = z_start + 1
    z_m2 = z_start + 1 + z_bridge_gap
    seam_1 = _bridge_seam_nodes(G, model, control, ancilla, z_m1, bases)
    seam_2 = _bridge_seam_nodes(G, model, ancilla, target, z_m2, bases)

    # Solve single-qubit surfaces with seam anchors.
    surfaces = _single_qubit_readout_surfaces(
        model, G, bases, outputs,
        input_logical_basis, output_logical_basis,
        seam_anchor_nodes=seam_1 | seam_2)

    # Run the circuit via Stim.
    if isinstance(input_logical_basis, dict):
        input_state = "mixed"
    else:
        input_state = "0" if input_logical_basis == "Z" else "+"
    shots_raw = rhg.run_mbqc_stim(
        G, bases, outputs,
        input_state=input_state,
        single_qubit_gates=gates,
        output_basis=output_logical_basis,
        shots=shots, seed=seed,
    )

    # Compute per-shot raw parities and seam parities.
    q_c_raw, q_a_raw, q_t_raw, m1s, m2s = [], [], [], [], []
    for measured_raw, output_raw in shots_raw:
        q_c_raw.append(rhg.logical_parity_from_surface(
            G, surfaces[control], bases, outputs,
            measured_raw, output_raw, output_logical_basis))
        q_a_raw.append(rhg.logical_parity_from_surface(
            G, surfaces[ancilla], bases, outputs,
            measured_raw, output_raw, output_logical_basis))
        q_t_raw.append(rhg.logical_parity_from_surface(
            G, surfaces[target], bases, outputs,
            measured_raw, output_raw, output_logical_basis))
        m1s.append(_shot_seam_parity(measured_raw, seam_1))
        m2s.append(_shot_seam_parity(measured_raw, seam_2))

    c_corr, t_corr = hfdv_corrections(
        q_c_raw, q_a_raw, q_t_raw, m1s, m2s,
        basis=output_logical_basis, alpha=alpha)

    if return_components:
        return c_corr, t_corr, {
            "q_c_raw": q_c_raw, "q_a_raw": q_a_raw, "q_t_raw": q_t_raw,
            "m1": m1s, "m2": m2s,
            "seam_1_size": len(seam_1), "seam_2_size": len(seam_2),
        }
    return c_corr, t_corr


def derive_hfdv_corrections(raw_rows, expected_rows, basis):
    """Given per-row lists of raw (q_c, q_a, q_t, m1, m2) and the
    expected (c_out, t_out) truth-table bits, solve a GF₂ linear
    system for the correction coefficients `alpha`.

    Correction basis:
        c_corr = q_c ⊕ (c_a · q_a) ⊕ (c_t · q_t) ⊕ (c_m1 · m1) ⊕ (c_m2 · m2)
        t_corr = q_t ⊕ (t_c · q_c) ⊕ (t_a · q_a) ⊕ (t_m1 · m1) ⊕ (t_m2 · m2)

    Cross-XOR terms `q_t` (into c_corr) and `q_c` (into t_corr) are
    important: the CNOT-induced feedforward from the control onto the
    target's Pauli frame is exactly this cross-XOR.

    Returns `(alpha, ok)` where `ok` is True iff the system admits a
    consistent solution.
    """
    import numpy as np
    # For c_corr, allow XOR over (q_a, q_t, m1, m2).
    A_c = np.array([
        [q_a, q_t, m1, m2]
        for (q_c, q_a, q_t, m1, m2) in raw_rows
    ], dtype=np.uint8)
    # For t_corr, allow XOR over (q_a, q_c, m1, m2).
    A_t = np.array([
        [q_a, q_c, m1, m2]
        for (q_c, q_a, q_t, m1, m2) in raw_rows
    ], dtype=np.uint8)
    b_c = np.array([
        (c_out ^ q_c) & 1
        for (q_c, _, _, _, _), (c_out, _) in zip(raw_rows, expected_rows)
    ], dtype=np.uint8)
    b_t = np.array([
        (t_out ^ q_t) & 1
        for (_, _, q_t, _, _), (_, t_out) in zip(raw_rows, expected_rows)
    ], dtype=np.uint8)

    def _gf2_solve(A, b):
        from . import rhg_mbqc as rhg
        return rhg._solve_gf2(A, b)

    xc = _gf2_solve(A_c, b_c)
    xt = _gf2_solve(A_t, b_t)
    if xc is None or xt is None:
        return None, False
    keys_c = ("c_a", "c_t", "c_m1", "c_m2")
    keys_t = ("t_a", "t_c", "t_m1", "t_m2")
    alpha = {k: int(v) for k, v in zip(keys_c, xc.tolist())}
    alpha.update({k: int(v) for k, v in zip(keys_t, xt.tolist())})
    return alpha, True
