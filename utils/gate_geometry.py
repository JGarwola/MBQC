"""Defect-tube geometry emitters for the logical gates.

Module-level functions that translate each logical gate into per-layer defect
tubes ("left-out stabilizers") on the RHG lattice: qubit arrangement
(`_MBQC_arangement_of_qubits`), logical Pauli supports
(`_MBQC_Logical_Pauli_on_qubit`), the braided CNOT family
(`_MBQC_Logical_CNOT*`, open/close/move helpers, compact + compact_legacy
variants), and the worldline Hadamard constructions (`_MBQC_Logical_Hadamard`,
half-lattice shift helpers).

These emit GEOMETRY only; the class in utils/cluster_model.py sequences them
into a computation. Not every construction here is a coherent gate. The
braided CNOTs with one-cell strand spacing and the worldline Hadamards are
measure-and-reprepare channels (noted per function). The paper's CNOT is
`_MBQC_Logical_CNOT_ft` with delta >= 3/2.
"""

import os

import numpy as np

def _MBQC_arangement_of_qubits(s1:int, s2:int, N:int):
    """
    get the locations of qubits that is realized by don't check stabilizers in MBQC 3D cluster state

    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        
    Returns:
        (qubit_idx, [x,y]) list: list of qubit index and its (x,y) coordinate in the 2D plane.

    """
    assert s1 >= 4, "s1 must be at least 4 for codes to be well-defined."
    # The two defect tubes for each logical qubit sit at y = s2//3 and
    # y = 2*s2//3. At s2 = 4 these collapse to y = 1 and y = 2 — gap
    # of one cell — leaving a single row of qubits between defects to
    # carry the logical-Z string. That single row's natural-state
    # measurement outcomes flip the logical readout with no decoder
    # redundancy, giving random fidelity even at p = 0. Require s2 >= 5
    # so that 2*s2//3 - s2//3 >= 2 (non-degenerate defect spacing).
    assert (2 * s2 // 3) - (s2 // 3) >= 2, (
        f"s2 too small for non-degenerate defect spacing: s2={s2} gives "
        f"defect rows at y={s2//3}, y={2*s2//3} (gap "
        f"{(2*s2//3)-(s2//3)}). Need s2 >= 5."
    )
    if N == 0:
        return []
    # Optional padding (diagnostics only): MBQC_HOLE_PAD="px,py" keeps the
    # hole layout of the (s1 - 2 px, s2 - py) lattice and surrounds it with
    # px columns on each side and py rows below. Unset = unchanged layout.
    pad = os.environ.get("MBQC_HOLE_PAD")
    if pad:
        px, py = (int(v) for v in pad.split(","))
        if px or py:
            return [(i, [x + px, y + py]) for i, (x, y)
                    in _MBQC_arangement_of_qubits_base(s1 - 2 * px, s2 - py, N)]
    return _MBQC_arangement_of_qubits_base(s1, s2, N)


def _MBQC_arangement_of_qubits_base(s1, s2, N):
    width_per_qubit = s1 // N
    qubits_index_coordinates = []
    if s2 % 2 == 0:
        for i in range(N):
            qubits_index_coordinates.append((i, [int(width_per_qubit * (i+0.5)), s2//3]))
            qubits_index_coordinates.append((i, [int(width_per_qubit * (i+0.5)), 2*s2//3]))
        return qubits_index_coordinates 
    else:
        for i in range(N):
            qubits_index_coordinates.append((i, [int(width_per_qubit * (i+0.5)), s2//3]))
            qubits_index_coordinates.append((i, [int(width_per_qubit * (i+0.5)), 2*s2//3]))
        return qubits_index_coordinates

def _boundary_plane_given_face_center(face_center):
    cx, cy = face_center
    cz = 0
    return {
            (cx-0.5, cy-0.5, cx+0.5, cy-0.5),
            (cx-0.5, cy-0.5, cx-0.5, cy+0.5),
            (cx-0.5, cy+0.5, cx+0.5, cy+0.5),
            (cx+0.5, cy-0.5, cx+0.5, cy+0.5),
        }
def _coboundary_line_given_point(point):
    px, py = point
    return {
        (px, py, px-1, py),
        (px, py, px+1, py),
        (px, py, px, py-1),
        (px, py, px, py+1),
    }
def _MBQC_Logical_Pauli_on_qubit(i, qubits_index_coordinates, gate = "X"):
    """
    get the locations of physical qubits that realize logical Pauli operator on the i-th qubit in MBQC 3D cluster state

    Args:
        i (int): index of the qubit.
        qubits_index_coordinates (list): output of _MBQC_3D_arangement_of_qubits function.
        gate (str): "X" or "Z" logical Pauli operator.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits realizing the logical Pauli operator.

    """
    coordinates = []
    for idx, coord in qubits_index_coordinates:
            if idx == i:
                coordinates.append(coord)
    if gate == "X":
        return _coboundary_line_given_point(coordinates[0])
    
    elif gate == "Z":
        X_operator_lines = [] # In the form of [x1, y1, x2, y2]
        dualx_1, dualy_1 = coordinates[0]
        dualx_2, dualy_2 = coordinates[1]
        assert dualx_1 == dualx_2, "X logical operator should be on the same vertical line."
        max_y = max(dualy_1, dualy_2)
        min_y = min(dualy_1, dualy_2)
        for y in range(int(min_y + 1), int(max_y) + 1):
            X_operator_lines.append([dualx_1, y, dualx_1, y-1])
        return X_operator_lines
    else:
        raise ValueError("Only 'X' and 'Z' logical Pauli operators are supported.")

def _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers(s1, s2, N, control_qubit, layer = 0):
    """
    get a cluster state graph that is realized by don't check face stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control (bool): whether to open the control face qubit or target face qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    sep = s1//N
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                #([dualx_1+0.5, y, dualx_1-0.5, y])
                x1, y1 = coord
                break
    x = x1
    y = s2//3 + 0.5
    unchecked_face = []
    # Only add face centres inside the grid [0.5, s1-0.5]
    if x - 0.5 >= 0.5:
        unchecked_face.append((x-0.5, y, layer, "F"))
    if x + 0.5 <= s1 - 0.5:
        unchecked_face.append((x+0.5, y, layer, "F"))
    i=0
    '''while i < 1:
        i += 1
        if x - 0.5 - i >= 0.5:
            unchecked_face.append( (x-0.5-i, y, layer + i, "F") )
        if x + 0.5 + i <= s1 - 0.5:
            unchecked_face.append( (x+0.5+i, y, layer + i, "F") )'''
    final_face_stabilizer_coor = (x-0.5-i, y, x+0.5+i, y)
    return unchecked_face, final_face_stabilizer_coor, layer + i

def _move_CNOT_face_qubit_to_bottom(s1, s2, N, control_qubit, final_face_stabilizer_coor, layer = 0):
    """
    get a cluster state graph that is realized by don't check face stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control (bool): whether to open the control face qubit or target face qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    unchecked_face = []
    x1, y1, x2, y2 = final_face_stabilizer_coor
    i = 0
    for j in range(2):
        i += 1
        unchecked_face.append( (x1, y1 - i, layer + i, "F") )
        unchecked_face.append( (x2, y2 - i, layer + i, "F") )
    final_face_stabilizer_coor = (x1, y1 - i, x2, y2 - i)
    return unchecked_face, final_face_stabilizer_coor, layer + i

def _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit, layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                x1, y1 = coord
                break
    y1 = s2//3
    y2 = 2*s2//3
    unchecked_vertex = [(x1, y1, layer, "V"), (x1, y2, layer, "V")]
    y_upper = max(y1, y2)
    y_lower = min(y1, y2)
    i=0

    while y_upper - y_lower > 1:
        i += 1
        y_upper -= 1
        y_lower += 1
        if y_upper == y_lower:
            unchecked_vertex.append( (x1, y_lower, layer + i, "V") )
        else:
            unchecked_vertex.append( (x1, y_lower, layer + i, "V") )
            unchecked_vertex.append( (x1, y_upper, layer + i, "V") )

    return unchecked_vertex, layer + i


def _close_1_vertex_logical_qubit_by_vertex_stabilizer_sl(
        s1, s2, N, control_qubit, layer=0):
    """Single-layer cap close (used by the compact-legacy CNOT).

    Instead of the cone-based close (which crawls 1 cell/layer per side and
    therefore takes O(s2) z-layers), this places a VERTICAL V-WALL at one z
    that connects the two defect tubes of the control's logical qubit at
    once. The wall has cells at (cx, y) for y in [cy_lo, cy_hi] at z=layer.

    Cost: ALWAYS one z-layer of advance, regardless of s2. The number of
    V-cells in the wall grows linearly with s2 but the z-depth does not.

    Returns: (cells, layer + 1).
    """
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qic:
        if idx == control_qubit:
            x1 = coord[0]
            break
    y1 = s2 // 3
    y2 = 2 * s2 // 3
    y_lo, y_hi = min(y1, y2), max(y1, y2)
    cells = [(x1, y, layer, "V") for y in range(y_lo, y_hi + 1)]
    return cells, layer + 1

def _move_CNOT_face_qubit_around_target_qubit(s1, s2, N, final_face_stabilizer_coor, control_qubit, target_qubit, layer = 0):
    """
    get a cluster state graph that is realized by don't check stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control_qubit (int): index of the control qubit.
        target_qubit (int): index of the target qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    assert target_qubit != control_qubit, "CNOT control and target qubits must be different."
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    sep = s1//N
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                #([dualx_1+0.5, y, dualx_1-0.5, y])
                cx1, cy1 = coord
            if idx == target_qubit:
                tx1, ty1 = coord
    cx = cx1
    tx = tx1
    ty = s2//3
    x1, y1, x2, y2 = final_face_stabilizer_coor
    x_bigger = max(x1, x2)
    x_smaller = min(x1, x2)
    y = y1
    y_moving = y2
    unchecked_face = []
    i=0
    sep_x = abs(tx - cx)
    if tx > cx:
        unchecked_face.append( (x_smaller, y, layer, "F") )
        unchecked_face.append( (x_bigger, y_moving, layer, "F") )
        while i < sep_x:
            i += 1
            x_bigger += 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )
        '''for j in range(int(y - ty) + 2):
            i += 1
            y_moving -= 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )'''
        for j in range(2):
            i += 1
            y_moving += 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )
        for j in range(3):
            x_bigger -= 1
            i += 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )
        for j in range(2):
            i += 1
            y_moving -= 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )
        count = 0
        while count < sep_x-3:
            count += 1
            i += 1
            x_bigger -= 1
            unchecked_face.append( (x_smaller, y, layer + i, "F") )
            unchecked_face.append( (x_bigger, y_moving, layer + i, "F") )
    else:
        unchecked_face.append( (x_bigger, y, layer, "F") )
        unchecked_face.append( (x_smaller, y_moving, layer, "F") )
        while i < sep_x:
            i += 1
            x_smaller -= 1
            unchecked_face.append( (x_bigger, y, layer + i, "F") )
            unchecked_face.append( (x_smaller, y_moving, layer + i, "F") )
        for j in range(2):
            i += 1
            y_moving += 1
            unchecked_face.append( (x_bigger, y, layer + i, "F") )
            unchecked_face.append( (x_smaller, y_moving, layer + i, "F") )
        for j in range(3):
            x_smaller += 1
            i += 1
            unchecked_face.append( (x_bigger, y, layer + i, "F") )
            unchecked_face.append( (x_smaller, y_moving, layer + i, "F") )
        for j in range(2):
            i += 1
            y_moving -= 1
            unchecked_face.append( (x_bigger, y, layer + i, "F") )
            unchecked_face.append( (x_smaller, y_moving, layer + i, "F") )
        count = 0
        while count < sep_x-3:
            count += 1
            i += 1
            x_smaller += 1
            unchecked_face.append( (x_bigger, y, layer + i, "F") )
            unchecked_face.append( (x_smaller, y_moving, layer + i, "F") )

    return unchecked_face, layer + i



def _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit, layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                x1, y1 = coord
                break
    y1 = s2//3
    y2 = 2*s2//3
    
    y_upper = max(y1, y2)
    y_lower = min(y1, y2)
    
    mid = (y_upper + y_lower) // 2
    unchecked_vertex = []
    
    if (y_upper - y_lower) % 2 == 0:
        # even distance: start from a single exact midpoint
        y_current_upper = mid
        y_current_lower = mid
        unchecked_vertex.append((x1, mid, layer, "V"))
    else:
        # odd distance: start from the two adjacent middle points
        y_current_upper = mid + 1
        y_current_lower = mid
        unchecked_vertex.append((x1, y_current_lower, layer, "V"))
        unchecked_vertex.append((x1, y_current_upper, layer, "V"))
        
    i=0
    while y_current_upper < y_upper:
        i += 1
        y_current_upper += 1
        y_current_lower -= 1
        unchecked_vertex.append( (x1, y_current_upper, layer + i, "V") )
        if y_current_lower != y_current_upper:
            unchecked_vertex.append( (x1, y_current_lower, layer + i, "V") )
            
    return unchecked_vertex, layer + i


def _open_1_vertex_logical_qubit_by_vertex_stabilizer_sl(
        s1, s2, N, control_qubit, layer=0):
    """Single-layer cap open (used by the compact-legacy CNOT).

    Mirror of _close_..._sl: place a vertical V-wall at one z that splits
    the merged region back into the control's two defect tubes. Cells at
    (cx, y) for y in [cy_lo, cy_hi] at z=layer.

    Cost: ALWAYS one z-layer of advance, regardless of s2.

    Returns: (cells, layer + 1).
    """
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qic:
        if idx == control_qubit:
            x1 = coord[0]
            break
    y1 = s2 // 3
    y2 = 2 * s2 // 3
    y_lo, y_hi = min(y1, y2), max(y1, y2)
    cells = [(x1, y, layer, "V") for y in range(y_lo, y_hi + 1)]
    return cells, layer + 1


def _move_CNOT_face_qubit_up(s1, s2, N, control_qubit, final_face_stabilizer_coor, layer = 0):
    """
    get a cluster state graph that is realized by don't check face stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control (bool): whether to open the control face qubit or target face qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    unchecked_face = []
    x1, y1, x2, y2 = final_face_stabilizer_coor
    i = 0
    unchecked_face.append( (x1, y1 + i, layer + i, "F") )
    unchecked_face.append( (x2, y2 + i, layer + i, "F") )
    for j in range(2):
        i += 1
        unchecked_face.append( (x1, y1 + i, layer + i, "F") )
        unchecked_face.append( (x2, y2 + i, layer + i, "F") )
    final_face_stabilizer_coor = (x1, y1 + i, x2, y2 + i)
    return unchecked_face, final_face_stabilizer_coor, layer + i


def _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer = 0):
    """
    get a cluster state graph that is realized by don't check face stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control_qubit (int): whether to open the control face qubit or target face qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    x1, y1, x2, y2 = final_face_stabilizer_coor
    unchecked_face = []
    x_larger = max(x1, x2)
    x_smaller = min(x1, x2)
    while x_larger > x_smaller+1:
        layer += 1
        x_larger -= 1
        x_smaller += 1
        unchecked_face.append( (x_larger, y1, layer, "F") )
        unchecked_face.append( (x_smaller, y2, layer, "F") )
    unchecked_face.append( ((x_larger+x_smaller)/2, (y1+y2)/2, layer+0.5, "F") )
    return unchecked_face, layer+1

def _Extend_unmeasured_stabilizers(unchecked_stabilizers, old_layer = 0, new_layer = 1, stab_type="V"):
    extend_unchecked_stabilizers = []
    x, y = unchecked_stabilizers
    for i in range(old_layer, new_layer+1):
        extend_unchecked_stabilizers.append( (x, y, i, stab_type) )
    return extend_unchecked_stabilizers


def _test_close_then_open_vertex_stabilizer_with_dual_cycle(s1, s2, N, control_qubit, init_layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                #([dualx_1+0.5, y, dualx_1-0.5, y])
                cx1, cy1 = coord
    cx = cx1
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    unchecked_stabilizers = []
    unchecked_stabilizers.extend([(cx, s2//3 + 0.5, init_layer - 0.5, "F")])
    unchecked_face1, final_face_stabilizer_coor, new_layer = _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers(s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked_stabilizers.extend(unchecked_face1)
    unchecked_face, final_face_stabilizer_coor, new_layer = _move_CNOT_face_qubit_to_bottom(s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=final_face_stabilizer_coor, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_face)
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy1), old_layer=init_layer, new_layer=new_layer, stab_type = "V")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy2), old_layer=init_layer, new_layer=new_layer, stab_type = "V")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    layer1 = new_layer
    unchecked_vertex1, new_layer = _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_vertex1)
    
    new_layer += 2
    
    unchecked_vertex2, new_layer = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_vertex2)
    layer_to_extend = new_layer
    
    x1, y1, x2, y2 = final_face_stabilizer_coor
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((x1, y1), old_layer=layer1, new_layer=new_layer, stab_type = "F")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((x2, y2), old_layer=layer1, new_layer=new_layer, stab_type = "F")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    
    unchecked_face, final_face_stabilizer_coor, new_layer = _move_CNOT_face_qubit_up(s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=final_face_stabilizer_coor, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_face)
    
    unchecked_face2, new_layer = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_face2)
    
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy1), old_layer=layer_to_extend, new_layer=new_layer, stab_type = "V")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy2), old_layer=layer_to_extend, new_layer=new_layer, stab_type = "V")
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    # Every non-control qubit is V-encoded here.
    for idx, coord in qubits_index_coordinates:
        if idx != control_qubit:
            cx1, cy1 = coord
            stype = "V"
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx1, cy1), old_layer=init_layer, new_layer=new_layer, stab_type=stype)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)


    return unchecked_stabilizers, new_layer

def _test_close_then_open_vertex_stabilizer(s1, s2, N, control_qubit, init_layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                #([dualx_1+0.5, y, dualx_1-0.5, y])
                cx1, cy1 = coord
    cx = cx1
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    unchecked_stabilizers = []
    unchecked_vertex1, new_layer = _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked_stabilizers.extend(unchecked_vertex1)
    
    new_layer += 2
    
    unchecked_vertex2, new_layer = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=new_layer)
    unchecked_stabilizers.extend(unchecked_vertex2)

    # Every non-control qubit is V-encoded here.
    for idx, coord in qubits_index_coordinates:
        if idx != control_qubit:
            cx1, cy1 = coord
            stype = "V"
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx1, cy1), old_layer=init_layer, new_layer=new_layer, stab_type=stype)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    return unchecked_stabilizers, new_layer

def test_dual_wraps_around_the_target_qubit(s1, s2, N, control_qubit, target_qubit, init_layer = 0):
    unchecked_face2, new_layer = _move_CNOT_face_qubit_around_target_qubit(s1, s2, N, final_face_stabilizer_coor=(0,0,0,0), control_qubit=control_qubit, target_qubit=target_qubit, layer=init_layer)
    return unchecked_face2, new_layer
    

def _MBQC_Logical_CNOT(s1:int, s2:int, N:int, control_qubit:int, target_qubit:int, init_layer = 0, qubit_basis=None):
    """
    get a cluster state graph that is realized by don't check stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """

    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                #([dualx_1+0.5, y, dualx_1-0.5, y])
                cx1, cy1 = coord
    cx = cx1
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    unchecked_stabilizers = []
    unchecked_stabilizers.extend([(cx, s2//3 + 0.5, init_layer - 0.5, "F")])
    # The first competing operations: closing the control qubits, wait for 3 steps

    # The second competing operations: opening CNOT face qubits, move it around the target and then closing the CNOT face qubits.
    unchecked_face1, final_face_stabilizer_coor, new_layer = _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers(s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked_stabilizers.extend(unchecked_face1)
    layer = new_layer
    unchecked_face, final_face_stabilizer_coor, layer = _move_CNOT_face_qubit_to_bottom(s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=final_face_stabilizer_coor, layer=layer)
    unchecked_stabilizers.extend(unchecked_face)
    
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy1), old_layer=init_layer, new_layer=layer)
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy2), old_layer=init_layer, new_layer=layer)
    unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    
    unchecked_vertex1, new_layer = _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=layer)
    unchecked_stabilizers.extend(unchecked_vertex1)
    layer_competing1 = new_layer+2
    
    unchecked_face2, new_layer = _move_CNOT_face_qubit_around_target_qubit(s1, s2, N, final_face_stabilizer_coor=final_face_stabilizer_coor, control_qubit=control_qubit, target_qubit=target_qubit, layer=layer)
    unchecked_stabilizers.extend(unchecked_face2)
    layer = new_layer
    layer_competing2 = new_layer

    if layer_competing1 >= layer_competing2:
        layer = layer_competing1
        # The first competing operations: closing the control qubits
        x1, y1, x2, y2 = final_face_stabilizer_coor
        extended_unchecked_stabilizers1 = _Extend_unmeasured_stabilizers((x1, y1), old_layer=layer_competing2, new_layer=layer_competing1, stab_type="F")
        unchecked_stabilizers.extend(extended_unchecked_stabilizers1)
        extended_unchecked_stabilizers2 = _Extend_unmeasured_stabilizers((x2, y2), old_layer=layer_competing2, new_layer=layer_competing1, stab_type="F")
        unchecked_stabilizers.extend(extended_unchecked_stabilizers2)

        # The second competing operations: opening the control qubits
        unchecked_vertex2, new_layer = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit = control_qubit, layer=layer)
        unchecked_stabilizers.extend(unchecked_vertex2)
        
        unchecked_face, final_face_stabilizer_coor, layer = _move_CNOT_face_qubit_up(s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=final_face_stabilizer_coor, layer=layer)
        unchecked_stabilizers.extend(unchecked_face)
        
        unchecked_face2, new_layer = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer=layer)
        unchecked_stabilizers.extend(unchecked_face2)
    elif layer_competing1 < layer_competing2:
        unchecked_vertex2, layer_open_final_logical = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit = control_qubit, layer=layer_competing1)
        unchecked_stabilizers.extend(unchecked_vertex2)
        
        unchecked_face, final_face_stabilizer_coor, layer = _move_CNOT_face_qubit_up(s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=final_face_stabilizer_coor, layer=layer_competing2)
        unchecked_stabilizers.extend(unchecked_face)
        
        unchecked_face2, layer_close_CNOT = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer=layer)
        unchecked_stabilizers.extend(unchecked_face2)

        if layer_close_CNOT > layer_open_final_logical:
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy1), old_layer=layer_open_final_logical, new_layer=layer_close_CNOT)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx, cy2), old_layer=layer_open_final_logical, new_layer=layer_close_CNOT)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)

        layer = max(layer_close_CNOT, layer_open_final_logical)
    for idx, coord in qubits_index_coordinates:
        if idx != control_qubit:
            cx1, cy1 = coord
            stype = qubit_basis[idx] if qubit_basis is not None else "V"
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx1, cy1), old_layer=init_layer, new_layer=layer, stab_type=stype)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)

    # Filter out face stabilizer coordinates that lie outside the grid.
    # Face centres must be in [0.5, s1-0.5] × [0.5, s2-0.5]; boundary
    # faces are automatically handled by PyMatching.
    def _in_grid(stab):
        x, y, L, stype = stab[:4]
        if stype == "F":                       # face (half-integer coords)
            return 0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
        return True                            # vertex (integer)
    unchecked_stabilizers = [s for s in unchecked_stabilizers if _in_grid(s)]

    return unchecked_stabilizers, layer


def _MBQC_Logical_CNOT_ft(s1, s2, N, control_qubit, target_qubit, init_layer=0,
                          qubit_basis=None, delta=0.5, south_extra=1, width=None,
                          cap="wall"):
    """The legacy braid (_MBQC_Logical_CNOT) with the dual loop kept `delta`
    cells from the primal holes it passes.

    Raussendorf, Harrington and Goyal (NJP 9, 199 (2007), Sec. 6) make the
    CNOT of their Fig. 1a fault tolerant by keeping every pair of defect
    segments a logical cell apart. A primal chain that leaves a hole, wraps a
    dual strand `delta` away and returns has length 2*delta + 2, so the
    legacy layout (delta = 1/2) caps the distance at 3. Here the dual pair
    opens 2*delta wide at y1 + delta, slides to y1 - delta - 1, and its
    moving strand circles the target's lower hole at the same clearance.
    The pair slides south `south_extra` rows beyond the clearance. The two
    dual strands are `width` cells apart (default 2 delta). A dual chain
    straight across between them closes a loop around the control's lower
    hole, so the Z-bar distance needs width >= 4; width must be odd for the
    closing zipper to end on a dual edge.
    delta = 1/2, south_extra = 1, cap = "cone" reproduces _MBQC_Logical_CNOT
    exactly.

    cap: how the control pair closes and reopens. "wall" joins
    the two holes by one straight primal bridge in a single layer (the
    rectangular close and reopen of RHG Fig. 1a). "cone" is the legacy
    helper, which crawls inward one row per layer and takes the hole rows
    as s2 // 3 and 2 s2 // 3, which is wrong on padded lattices
    (MBQC_HOLE_PAD).

    Keep delta >= 3/2. With the strands one cell apart (delta = 1/2) the
    dual-tube builder bridges them diagonally between layers, which cuts the
    ring into three small loops, one around each of control-in, target and
    control-out. Each measures its qubit's Xbar, so the legacy braid is a
    measure-and-reprepare channel (diagnostics/ft/choi.py).
    """
    assert delta % 1 == 0.5
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    cx = next(c[0] for i, c in qic if i == control_qubit)
    tx = next(c[0] for i, c in qic if i == target_qubit)
    y1, y2 = sorted({c[1] for i, c in qic if i == control_qubit})
    k = int(2 * delta + south_extra)             # rows per north/south move
    assert tx + delta - (k + 1) >= cx - delta + (int(2 * delta) if width is None else int(width)), \
        "target too close for this clearance and width"
    width = int(2 * delta) if width is None else int(width)
    assert width % 2 == 1, "the closing zipper needs an odd strand separation"
    xa, xb, yo = cx - delta, cx - delta + width, y1 + delta
    stabs = [(x, yo, init_layer - 0.5, "F") for x in np.arange(xa + 0.5, xb)]
    stabs += [(xa, yo, init_layer, "F"), (xb, yo, init_layer, "F")]
    for i in range(1, k + 1):                    # slide south past the hole
        stabs += [(xa, yo - i, init_layer + i, "F"), (xb, yo - i, init_layer + i, "F")]
    layer = init_layer + k
    ys = yo - k
    tubes_up = (_Extend_unmeasured_stabilizers((cx, y1), old_layer=init_layer, new_layer=layer)
                + _Extend_unmeasured_stabilizers((cx, y2), old_layer=init_layer, new_layer=layer))

    assert cap in ("wall", "cone")

    def wall(layer):          # straight bridge between the control's holes
        return [(cx, y, layer, "V") for y in range(y1, y2 + 1)], layer

    def close_cap(layer):
        if cap == "wall":
            return wall(layer)
        return _close_1_vertex_logical_qubit_by_vertex_stabilizer(
            s1, s2, N, control_qubit=control_qubit, layer=layer)

    def open_cap(layer):
        if cap == "wall":
            return wall(layer)
        return _open_1_vertex_logical_qubit_by_vertex_stabilizer(
            s1, s2, N, control_qubit=control_qubit, layer=layer)

    close, new_layer = close_cap(layer)
    # get_defect_tubes_primal joins diagonal neighbours one layer apart and
    # routes from the earlier-listed cell. Listing the wall before the tubes
    # routes the corner along the wall and the tube, so the close stays a
    # clean rectangle; the cone keeps its original order.
    stabs += (close + tubes_up) if cap == "wall" else (tubes_up + close)
    layer_competing1 = new_layer + 2

    # the moving strand circles the target's lower hole
    i, xm, ym = 0, xb, ys
    stabs += [(xa, ys, layer, "F"), (xm, ym, layer, "F")]
    for dx, dy, n in ((1, 0, int(tx + delta - xb)), (0, 1, k), (-1, 0, k + 1),
                      (0, -1, k), (-1, 0, int(tx + delta - (k + 1) - xb))):
        for _ in range(n):
            i += 1
            xm, ym = xm + dx, ym + dy
            stabs += [(xa, ys, layer + i, "F"), (xm, ym, layer + i, "F")]
    layer_competing2 = layer + i
    face = (xa, ys, xm, ym)

    def move_up(face, layer):
        x1_, y1_, x2_, y2_ = face
        out = [(x1_, y1_ + j, layer + j, "F") for j in range(k + 1)]
        out += [(x2_, y2_ + j, layer + j, "F") for j in range(k + 1)]
        return out, (x1_, y1_ + k, x2_, y2_ + k), layer + k

    if layer_competing1 >= layer_competing2:
        layer = layer_competing1
        x1_, y1_, x2_, y2_ = face
        stabs += _Extend_unmeasured_stabilizers((x1_, y1_), old_layer=layer_competing2,
                                                new_layer=layer_competing1, stab_type="F")
        stabs += _Extend_unmeasured_stabilizers((x2_, y2_), old_layer=layer_competing2,
                                                new_layer=layer_competing1, stab_type="F")
        opn, new_layer = open_cap(layer)
        stabs += opn
        up, face, layer = move_up(face, layer)
        stabs += up
        cl, new_layer = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(face, layer=layer)
        stabs += cl
    else:
        opn, layer_open_final = open_cap(layer_competing1)
        stabs += opn
        up, face, layer = move_up(face, layer_competing2)
        stabs += up
        cl, layer_close = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(face, layer=layer)
        stabs += cl
        if layer_close > layer_open_final:
            stabs += _Extend_unmeasured_stabilizers((cx, y1), old_layer=layer_open_final,
                                                    new_layer=layer_close)
            stabs += _Extend_unmeasured_stabilizers((cx, y2), old_layer=layer_open_final,
                                                    new_layer=layer_close)
        layer = max(layer_close, layer_open_final)
    for idx, coord in qic:
        if idx != control_qubit:
            stype = qubit_basis[idx] if qubit_basis is not None else "V"
            stabs += _Extend_unmeasured_stabilizers(tuple(coord), old_layer=init_layer,
                                                    new_layer=layer, stab_type=stype)

    def _in_grid(stab):
        x, y, L, stype = stab[:4]
        if stype == "F":
            return 0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
        return True
    stabs = [(float(x) if t == "F" else x, y, L, t) for x, y, L, t in stabs]
    return [s for s in stabs if _in_grid(s)], layer


def _MBQC_Logical_CNOT_compact(
    s1: int,
    s2: int,
    N: int,
    control_qubit: int,
    target_qubit: int,
    init_layer: int = 0,
    qubit_basis=None,
    d_t: int = 3,
):
    """
    Compact 'ring-at-constant-z' braid CNOT.

    Implements the topological CNOT (paper arXiv:2412.09781v3, §3.3 + Fig. 4)
    as a closed rectangular F-defect loop sitting in the (x, y) plane at
    constant z, encircling the lower V-tube of *both* control and target.
    The loop is replicated for ``d_t`` consecutive layers (fault-tolerance
    thickness in time).

    Control's and target's V-tubes remain straight throughout (no
    close-then-reopen). Time cost is O(d_t), independent of |x_target -
    x_control|.

    The correlation-surface footprint test shows that this static ring
    acts as the identity, not a CNOT (each output surface couples only to
    its own input). It is kept as a regression for that failure mode.

    Returns
    -------
    unchecked_stabilizers : list of (x, y, layer, type) tuples
        F-faces forming the closed loop + V-stabilizers extending all
        logical qubits over the gate window.
    end_layer : int
        The first layer *after* the gate; assign this to model.layer.
    """
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)

    # Unique (x) per qubit-id (each idx appears twice in
    # qubits_index_coordinates — once for the lower defect, once for upper).
    qubit_x: dict[int, int] = {}
    for idx, (x, _) in qubits_index_coordinates:
        qubit_x[idx] = x

    cx = qubit_x[control_qubit]
    tx = qubit_x[target_qubit]
    cy_lo = s2 // 3
    cy_hi = 2 * s2 // 3

    unchecked: list[tuple] = []

    # Build the F-ring in (x, y) at fixed z. The loop is 1 unit cell tall
    # in y (y = cy_lo ± 0.5) so it encloses the row y = cy_lo, and spans
    # x from (min(cx, tx) - 0.5) to (max(cx, tx) + 0.5), enclosing both
    # control's and target's lower V-defects.
    x_lo = min(cx, tx) - 0.5
    x_hi = max(cx, tx) + 0.5
    y_top = cy_lo + 0.5
    y_bot = cy_lo - 0.5

    ring_xy: list[tuple[float, float]] = []
    # top + bottom edges: one F-face per x-cell along the loop
    x = x_lo
    while x <= x_hi + 1e-9:
        ring_xy.append((x, y_top))
        ring_xy.append((x, y_bot))
        x += 1.0
    # The loop is 1 cell tall, so the left/right "sides" of the rectangle
    # are just the corners — already in ring_xy.

    end_layer = init_layer + d_t
    for L in range(init_layer, end_layer):
        for (x, y) in ring_xy:
            unchecked.append((x, y, L, "F"))

    # Straight V-tubes for ALL logical qubits over the gate window
    # (init_layer .. end_layer inclusive). For each qubit we have two
    # V-defects: lower (cy_lo) and upper (cy_hi).
    for idx, x_q in qubit_x.items():
        stype = qubit_basis[idx] if qubit_basis is not None else "V"
        for y_def in (cy_lo, cy_hi):
            # If the qubit's encoding is "F", the dual representation sits
            # at half-integer coords (same convention as Id()).
            if stype == "F":
                xx, yy = x_q - 0.5, y_def - 0.5
            else:
                xx, yy = x_q, y_def
            for L in range(init_layer, end_layer + 1):
                unchecked.append((xx, yy, L, stype))

    # Boundary filter — same logic as _MBQC_Logical_CNOT.
    def _in_grid(stab):
        x, y, L, stype = stab[:4]
        if stype == "F":
            return 0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
        return True
    unchecked = [s for s in unchecked if _in_grid(s)]

    return unchecked, end_layer


def _move_CNOT_face_qubit_around_target_qubit_compact(
        s1, s2, N, final_face_stabilizer_coor, control_qubit, target_qubit,
        layer=0):
    """COMPRESSED finger sweep (drop-in for _move_CNOT_face_qubit_around_
    target_qubit).  Legacy walks the right F-strand 1 grid/layer all the way
    out to the target and back (~2*sep_x layers).  Here each *crawl* is laid
    as a single-layer CONTIGUOUS run, so the finger costs 3 layers regardless
    of sep_x:

        layer+1 : bottom run   y=y0,    x = x_bigger .. tx+0.5   (full run)
        layer+2 : right climb  x=tx+0.5, y = y0 .. y_top         (full run)
        layer+3 : top run back y=y_top, x = x_bigger .. tx+0.5   (full run)

    The left strand (x_smaller, y0) is held at every layer so the loop stays
    connected to the control cuff.  Consecutive layers overlap (the run always
    re-includes x_bigger / the corner), so the membrane is a connected swept
    worldsheet.  Returns (faces, final_coor, layer).
    """
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    cx = tx = None
    for idx, coord in qic:
        if idx == control_qubit:
            cx = coord[0]
        if idx == target_qubit:
            tx = coord[0]
    x1, y1, x2, y2 = final_face_stabilizer_coor
    x_smaller = min(x1, x2)          # left anchor (control cuff left wall, bottom)
    x_bigger = max(x1, x2)           # right strand start
    y0 = y1                          # bottom row (boundary side)
    y_top = s2 // 3 + 0.5            # top of the lower-tube row
    x_far = tx + 0.5                 # right wall column (just past target)

    def _run_x(xa, xb):
        xs, x = [], min(xa, xb)
        while x <= max(xa, xb) + 1e-9:
            xs.append(round(x, 6)); x += 1.0
        return xs

    def _run_y(ya, yb):
        ys, y = [], min(ya, yb)
        while y <= max(ya, yb) + 1e-9:
            ys.append(round(y, 6)); y += 1.0
        return ys

    faces = []
    i = 0
    # start: anchor + right strand at the bottom corner
    faces.append((x_smaller, y0, layer + i, "F"))
    faces.append((x_bigger, y0, layer + i, "F"))
    # (1) bottom run out to the target column
    i += 1
    for x in _run_x(x_bigger, x_far):
        faces.append((x, y0, layer + i, "F"))
    faces.append((x_smaller, y0, layer + i, "F"))           # hold anchor
    # (2) right climb up the target column
    i += 1
    for y in _run_y(y0, y_top):
        faces.append((x_far, y, layer + i, "F"))
    faces.append((x_smaller, y0, layer + i, "F"))           # hold anchor
    # (3) top run back toward the cuff
    i += 1
    for x in _run_x(x_bigger, x_far):
        faces.append((x, y_top, layer + i, "F"))
    faces.append((x_smaller, y0, layer + i, "F"))           # hold anchor
    # (4) left climb-DOWN: close the rectangle by bringing the right strand
    #     back down to the bottom at x_bigger.  WITHOUT this 4th side the
    #     finger is an open 3-sided arc that does NOT link the target tube
    #     (the X_0 surface then cannot be closed).
    i += 1
    for y in _run_y(y0, y_top):
        faces.append((x_bigger, y, layer + i, "F"))
    faces.append((x_smaller, y0, layer + i, "F"))           # hold anchor
    # right strand is back at (x_bigger, y0): the cuff is again at the bottom,
    # so return the ORIGINAL bottom coordinate (NOT an updated one) -- the
    # caller's _move_CNOT_face_qubit_up then lifts the cuff from the bottom
    # and caps it at the control mouth, exactly as in legacy.
    final = (x_smaller, y0, x_bigger, y0)
    return faces, final, layer + i


# ── Single-layer ("+i removed") variants of the F-move helpers ───────────────
# Identical to the legacy helpers above EXCEPT the layer argument of every
# emitted face is the constant `layer` instead of `layer + i`.  i.e. the move
# that legacy spreads diagonally over i z-slices is laid IN-PLANE at a single z.
# Each returns (faces, final_coor, layer + 1): the move consumes ONE z-layer
# (the +1 just advances to the next free layer for the following phase) rather
# than the i layers legacy consumed.

def _move_CNOT_face_qubit_to_bottom_sl(s1, s2, N, control_qubit, final_face_stabilizer_coor, layer=0):
    unchecked_face = []
    x1, y1, x2, y2 = final_face_stabilizer_coor
    i = 0
    for j in range(2):
        i += 1
        unchecked_face.append((x1, y1 - i, layer, "F"))   # layer (not layer+i)
        unchecked_face.append((x2, y2 - i, layer, "F"))
    final_face_stabilizer_coor = (x1, y1 - i, x2, y2 - i)
    return unchecked_face, final_face_stabilizer_coor, layer + 1


def _move_CNOT_face_qubit_up_sl(s1, s2, N, control_qubit, final_face_stabilizer_coor, layer=0):
    unchecked_face = []
    x1, y1, x2, y2 = final_face_stabilizer_coor
    i = 0
    unchecked_face.append((x1, y1 + i, layer, "F"))
    unchecked_face.append((x2, y2 + i, layer, "F"))
    for j in range(2):
        i += 1
        unchecked_face.append((x1, y1 + i, layer, "F"))
        unchecked_face.append((x2, y2 + i, layer, "F"))
    final_face_stabilizer_coor = (x1, y1 + i, x2, y2 + i)
    return unchecked_face, final_face_stabilizer_coor, layer + 1


def _close_1_CNOT_face_qubit_sl(final_face_stabilizer_coor, layer=0):
    """Single-layer close: zip the two strands together in-plane at `layer`
    (legacy advanced `layer` each zip step)."""
    x1, y1, x2, y2 = final_face_stabilizer_coor
    unchecked_face = []
    x_larger = max(x1, x2)
    x_smaller = min(x1, x2)
    while x_larger > x_smaller + 1:
        x_larger -= 1
        x_smaller += 1
        unchecked_face.append((x_larger, y1, layer, "F"))
        unchecked_face.append((x_smaller, y2, layer, "F"))
    unchecked_face.append(((x_larger + x_smaller) / 2, (y1 + y2) / 2, layer + 0.5, "F"))
    return unchecked_face, layer + 1


def _move_CNOT_face_qubit_around_target_qubit_v10(
        s1, s2, N, final_face_stabilizer_coor, control_qubit, target_qubit,
        layer=0, rail_gap=1):
    """v10 around-target sweep: collapse the horizontal x-runs to single
    z-planes (the '+i removed' idea) BUT keep the bottom rail (y=y0) and the
    top rail (y=y_top) on DIFFERENT z, separated by `rail_gap` layers, so the
    dual F-loop stays NON-planar (a 1D loop the target V-tube threads) rather
    than collapsing to a contractible in-plane disk (which acts as identity).

      z = Z0          : bottom rail  y=y0,  x = x_anchor .. x_far   (full run)
                        + right riser cells climbing y0->y_top at x_far
      z = Z0+rail_gap : top rail     y=y_top, x = x_mover .. x_far  (full run)
                        + left riser cells descending y_top->y0 at x_mover
                        + anchor held at (x_anchor, y0)

    Risers are placed so consecutive cells are Chebyshev-distance 1 across the
    z-gap (e.g. (x_far,y_top-1,Z0) <-> (x_far,y_top,Z1)), keeping the loop a
    single connected object.  Legacy's ~2*sep_x layers -> rail_gap+1 (=2).
    """
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qic:
        if idx == control_qubit:
            cx1, cy1 = coord
        if idx == target_qubit:
            tx1, ty1 = coord
    cx, tx = cx1, tx1
    x1, y1, x2, y2 = final_face_stabilizer_coor
    x_anchor = min(x1, x2)        # left strand, stays near the control
    x_mover = max(x1, x2)         # right strand, sweeps to the target
    y0 = y1                       # bottom row (boundary side)
    y_top = s2 // 3 + 0.5         # top of the lower-tube row
    x_far = tx + 0.5              # right wall (just past the target)

    def xrun(xa, xb):
        xs, x = [], min(xa, xb)
        while x <= max(xa, xb) + 1e-9:
            xs.append(round(x, 6)); x += 1.0
        return xs

    def yrun_open(ya, yb):
        # interior y-cells strictly between ya and yb
        ys, y = [], min(ya, yb) + 1.0
        while y < max(ya, yb) - 1e-9:
            ys.append(round(y, 6)); y += 1.0
        return ys

    Z0 = layer
    Z1 = layer + rail_gap
    faces = []
    # bottom rail at Z0
    for x in xrun(x_anchor, x_far):
        faces.append((x, y0, Z0, "F"))
    # right riser (interior y) at Z0 -- climbs toward the top rail
    for y in yrun_open(y0, y_top):
        faces.append((x_far, y, Z0, "F"))
    # top rail at Z1
    for x in xrun(x_mover, x_far):
        faces.append((x, y_top, Z1, "F"))
    # left riser (interior y) at Z1 -- descends back toward the bottom
    for y in yrun_open(y0, y_top):
        faces.append((x_mover, y, Z1, "F"))
    # hold the anchor on the top-rail layer too, so the left wall connects
    faces.append((x_anchor, y0, Z1, "F"))

    final = (x_anchor, y0, x_mover, y0)
    return faces, final, layer + rail_gap + 1


def _MBQC_Logical_CNOT_compact_v10(s1, s2, N, control_qubit, target_qubit,
                                   init_layer=0, qubit_basis=None, rail_gap=1):
    """Compact braid with F-moves collapsed in-plane via '+i removed'.

    The around-target sweep keeps a `rail_gap`-layer z-separation between
    its two horizontal rails, so the dual loop stays non-planar and links the
    target V-tube (a planar in-plane disk would act as identity). The control
    pinch is kept. Used as the base of `_MBQC_Logical_CNOT_compact_legacy`.
    """
    qic = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qic:
        if idx == control_qubit:
            cx1, cy1 = coord
    cx = cx1
    cy2 = 2 * s2 // 3
    cy1 = s2 // 3

    unchecked = []
    unchecked.extend([(cx, s2 // 3 + 0.5, init_layer - 0.5, "F")])  # opening cap

    uf1, ffc, layer = _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers(
        s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked.extend(uf1)
    uf, ffc, layer = _move_CNOT_face_qubit_to_bottom_sl(
        s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=ffc, layer=layer)
    unchecked.extend(uf)

    unchecked.extend(_Extend_unmeasured_stabilizers((cx, cy1), old_layer=init_layer, new_layer=layer))
    unchecked.extend(_Extend_unmeasured_stabilizers((cx, cy2), old_layer=init_layer, new_layer=layer))

    # PINCH: close the control -- single-layer V-wall (was multi-layer cone)
    uv1, layer = _close_1_vertex_logical_qubit_by_vertex_stabilizer_sl(
        s1, s2, N, control_qubit=control_qubit, layer=layer)
    unchecked.extend(uv1)

    # around-target sweep with a z-gap between the rails (NON-planar)
    ffc_pre = ffc
    uf2, ffc, layer = _move_CNOT_face_qubit_around_target_qubit_v10(
        s1, s2, N, final_face_stabilizer_coor=ffc,
        control_qubit=control_qubit, target_qubit=target_qubit,
        layer=layer, rail_gap=rail_gap)
    unchecked.extend(uf2)
    ffc = ffc_pre

    # REOPEN the control -- single-layer V-wall (was multi-layer cone)
    uv2, layer = _open_1_vertex_logical_qubit_by_vertex_stabilizer_sl(
        s1, s2, N, control_qubit=control_qubit, layer=layer)
    unchecked.extend(uv2)

    # climb the cuff up and cap it -- IN PLANE
    uf, ffc, layer = _move_CNOT_face_qubit_up_sl(
        s1, s2, N, control_qubit=control_qubit, final_face_stabilizer_coor=ffc, layer=layer)
    unchecked.extend(uf)
    uf2c, layer = _close_1_CNOT_face_qubit_sl(ffc, layer=layer)
    unchecked.extend(uf2c)

    for idx, coord in qic:
        if idx != control_qubit:
            cxq, cyq = coord
            stype = qubit_basis[idx] if qubit_basis is not None else "V"
            unchecked.extend(_Extend_unmeasured_stabilizers((cxq, cyq), old_layer=init_layer, new_layer=layer, stab_type=stype))

    def _in_grid(stab):
        x, y, L, t = stab[:4]
        if t == "F":
            return 0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
        return True
    unchecked = [s for s in unchecked if _in_grid(s)]
    return unchecked, layer


def _MBQC_Logical_CNOT_compact_legacy(s1, s2, N, control_qubit, target_qubit,
                                      init_layer=0, qubit_basis=None,
                                      rail_gap=1):
    """Compact form of the legacy CNOT braid (`_MBQC_Logical_CNOT`).

    Built on top of _MBQC_Logical_CNOT_compact_v10 (which uses the legacy
    braid's helpers with their F-moves collapsed to single-z 'sl' variants
    and a `rail_gap` z-separation between the around-target loop's two
    rails, keeping the dual loop non-planar). v10 alone places the F-defect
    as SIX DISJOINT SLABS (at z = 1.5, 2, 4, 5, 7, 8.5) with empty layers
    at z = 3, 6, 8 between them, which the GF(2) surface solver routes
    around, so it acts as identity. This helper post-processes v10's output
    to add bridge F-cells at each empty integer z-layer between consecutive
    F-slabs (taking the union of the two adjacent slabs' cells), turning the
    F-defect into ONE CONNECTED tube. The result has the SAME asymmetric
    X-sector correlation-surface footprint as the legacy 18-layer braid at
    ~10 layers and 4-7x faster wall-clock at d in {6, 9}. Like the legacy
    braid it is a measure-and-reprepare channel (its strands are one cell
    apart, see `_MBQC_Logical_CNOT_ft`), so it is kept for regressions only.
    """
    from collections import defaultdict as _dd
    unchecked, end_layer = _MBQC_Logical_CNOT_compact_v10(
        s1, s2, N, control_qubit, target_qubit,
        init_layer=init_layer, qubit_basis=qubit_basis, rail_gap=rail_gap)

    F_by_z = _dd(set)
    for s in unchecked:
        if s[3] == "F":
            F_by_z[float(s[2])].add((float(s[0]), float(s[1])))

    f_zs = sorted(F_by_z)
    if len(f_zs) < 2:
        return unchecked, end_layer

    bridges = []
    for a, b in zip(f_zs[:-1], f_zs[1:]):
        if b - a <= 1.0 + 1e-6:
            continue
        bridge_cells = F_by_z[a] | F_by_z[b]
        z_int = int(a) + 1
        while z_int < b - 1e-6:
            for (x, y) in bridge_cells:
                bridges.append((x, y, float(z_int), "F"))
            z_int += 1

    unchecked = unchecked + bridges

    def _in_grid(stab):
        x, y, L, t = stab[:4]
        if t == "F":
            return 0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
        return True
    unchecked = [s for s in unchecked if _in_grid(s)]
    return unchecked, end_layer


def _shift_half_lattice_around_target_qubit(s1, s2, N, target_qubit, layer = 0):
    """
    get a cluster state graph that is realized by don't check stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        target_qubit (int): index of the target qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    unusual_connections = []
    discarded_qubits = []
    next_layer = layer + 1
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == target_qubit:
                cx, cy1 = coord
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    range_of_shift_x = np.arange(int(cx)-2, int(cx)+2)
    range_of_shift_y = np.arange(int(cy1)-2, int(cy2)+2)
    for x in range_of_shift_x:
        for y in range_of_shift_y:
            connection = (x, y, layer, x-0.5, y-0.5, next_layer)
            unusual_connections.append(connection)
            discarded_qubits.append((x, y, layer, x, y, next_layer))
    return unusual_connections, discarded_qubits, next_layer

def _close_1_Hadamard_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer = 0):
    """
    get a cluster state graph that is realized by don't check face stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.
        control_qubit (int): whether to open the control face qubit or target face qubit.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    x1, y1, x2, y2 = final_face_stabilizer_coor
    unchecked_face = []
    y_larger = max(y1, y2)
    y_smaller = min(y1, y2)
    while y_larger > y_smaller:
        unchecked_face.append( (x1, y_larger, layer, "F") )
        unchecked_face.append( (x2, y_smaller, layer, "F") )
        y_larger -= 1
        y_smaller += 1
        layer += 1
    
    return unchecked_face, layer+1

def _open_1_Hadamard_logical_qubit_by_not_checking_vertex_stabilizers(s1, s2, N, target_qubit, layer = 0):
    unchecked_stabilizers = []
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == target_qubit:
                cx, cy1 = coord
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    upper_y = s2//2
    lower_y = s2//2
    for i in range(2):
        unchecked_stabilizers.append((cx-i, upper_y, layer, "V"))
        unchecked_stabilizers.append((cx+i, lower_y, layer, "V"))
        layer += 1
    layer1 = layer
    layer2 = layer
    while upper_y < cy2:
        upper_y += 1
        unchecked_stabilizers.append((cx-1, upper_y, layer1, "V"))
        layer1 += 1
    while lower_y > cy1:
        lower_y -= 1
        unchecked_stabilizers.append((cx+1, lower_y, layer2, "V"))
        layer2 += 1
    if layer1 > layer2:
        layer = layer1
        unchecked_stabilizers.append((cx+1, lower_y, layer-1, "V"))
    else:
        layer = layer2
        unchecked_stabilizers.append((cx-1, upper_y, layer-1, "V"))
    for i in range(2):
        unchecked_stabilizers.append((cx-1+i, upper_y, layer, "V"))
        unchecked_stabilizers.append((cx+1-i, lower_y, layer, "V"))
        layer += 1
    return unchecked_stabilizers, layer


def _MBQC_Logical_Hadamard(s1:int, s2:int, N:int, target_qubit:int, init_layer = 0):
    """
    get a cluster state graph that is realized by don't check stabilizers in MBQC 3D cluster state
    Args:
        s1 (int): Size in the direction to separate qubits.
        s2 (int): Size in the direction to operate Z for each qubit.
        N (int): Number of qubits.

    Returns:
        list: list of (x,y) coordinate in the 2D plane for physical qubits.

    """
    unchecked_stabilizers = []
    layer = init_layer
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == target_qubit:
                cx, cy1 = coord
    if s2%2 == 1:
        cy2 = 2*s2//3
        cy1 = s2//3
    else:
        cy2 = 2*s2//3
        cy1 = s2//3
    unchecked_stabilizers.append((cx, cy1, layer, "V"))
    unchecked_stabilizers.append((cx, cy2, layer, "V"))
    unusual_connections, discarded_qubits, layer = _shift_half_lattice_around_target_qubit(s1, s2, N, target_qubit, layer=layer)
    unchecked_stabilizers.append((cx-0.5, cy1-0.5, layer, "F"))
    unchecked_stabilizers.append((cx-0.5, cy2-0.5, layer, "F"))
    
    unchecked_face, layer1 = _open_1_Hadamard_logical_qubit_by_not_checking_vertex_stabilizers(s1, s2, N, target_qubit, layer=layer)
    unchecked_stabilizers.extend(unchecked_face)
    unchecked_face, layer2 = _close_1_Hadamard_face_qubit_by_not_checking_face_stabilizers((cx-0.5, cy1-0.5, cx-0.5, cy2-0.5), layer=layer)
    unchecked_stabilizers.extend(unchecked_face)
    layer = max(layer1, layer2)
    for idx, coord in qubits_index_coordinates:
        if idx != target_qubit:
            cx1, cy1 = coord
            stype = "V"
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx1, cy1), old_layer=0, new_layer=layer, stab_type=stype)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    return unchecked_stabilizers, discarded_qubits, unusual_connections, layer

def get_qubit_coordinates(vertex1_coor, vertex2_coor):
        return (vertex1_coor[0]+vertex2_coor[0])/2, (vertex1_coor[1]+vertex2_coor[1])/2, (vertex1_coor[2]+vertex2_coor[2])/2

