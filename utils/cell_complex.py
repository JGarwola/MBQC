import networkx as nx
from itertools import product
import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, Iterable, Any

def generate_cells(dim: int, points=None, s1=None, s2=None, s3=None, shift=(0, 0, 0), pad=1):
    """
    Generic cell generator.

    Parameters:
        dim: dimension of requested cells (0,1,2,3)
        points: iterable of input points (for dim>0). For dim==0 or dim==3 this can be None
                in which case s1,s2,s3 are used to generate a regular grid.
        s1,s2,s3: integer sizes used when `points` is None (for grid generation)
        shift: applied to 0-cells when generating a grid
        pad: padding used for grid ranges

    Returns:
        list of generated cells:
          - dim==0: list of 0-cell coordinates
          - dim==1: list of links as (x1,y1,z1,x2,y2,z2)
          - dim==2: list of faces as (x1,y1,z1,x2,y2,z2)
          - dim==3: list of cube center coordinates
    """
    # dim 0: return vertex positions
    if dim == 0:
        if points is not None:
            return list(points)
        if s1 is None or s2 is None or s3 is None:
            raise ValueError("s1, s2, s3 must be provided when points is None for dim==0")
        sx, sy, sz = shift
        return [
            (x + sx, y + sy, z + sz)
            for x, y, z in product(
                range(-pad, s1 + pad),
                range(-pad, s2 + pad),
                range(-pad, s3 + pad),
            )
        ]

    # dim 3: return cube centers
    if dim == 3:
        if points is not None:
            return list(points)
        if s1 is None or s2 is None or s3 is None:
            raise ValueError("s1, s2, s3 must be provided when points is None for dim==3")
        return [
            (x + 0.5, y + 0.5, z + 0.5)
            for x in range(-pad, s1 + pad - 1)
            for y in range(-pad, s2 + pad - 1)
            for z in range(-pad, s3 + pad - 1)
        ]

    # For dim 1 and 2 we expect `points` to be provided as an iterable of coordinates
    if points is None:
        raise ValueError(f"points must be provided for dim={dim}")

    point_set = set(points)
    elems = []

    if dim == 1:
        # generate links between nearest neighbours along axes
        for x, y, z in points:
            for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                nbr = (x + dx, y + dy, z + dz)
                if nbr in point_set:
                    elems.append((x, y, z, *nbr))
        return elems

    if dim == 2:
        # generate faces between neighbouring cube centers
        for x, y, z in points:
            for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                nbr = (x + dx, y + dy, z + dz)
                if nbr in point_set:
                    elems.append((x, y, z, *nbr))
        return elems

    raise ValueError(f"Unsupported dimension: {dim}")

def boundary_1(link):
    """
    returns G_0, at the boundary of a given link in G_1
    """
    x1, y1, z1, x2, y2, z2 = link
    return {(x1, y1, z1), (x2, y2, z2)}

def boundary_2(face):
    """
    input: endpoint position of a link going though a face

    output: four pairs of endpoints, representing G_1 boundaries
    """
    z1, z2, z3, z1p, z2p, z3p = face

    # face normal direction
    dx = z1p - z1
    dy = z2p - z2
    dz = z3p - z3

    cx = (z1 + z1p) / 2
    cy = (z2 + z2p) / 2
    cz = (z3 + z3p) / 2

    if dx == 1:
        return {
            (cx, cy-0.5, cz-0.5, cx, cy-0.5, cz+0.5),
            (cx, cy-0.5, cz-0.5, cx, cy+0.5, cz-0.5),
            (cx, cy+0.5, cz-0.5, cx, cy+0.5, cz+0.5),
            (cx, cy-0.5, cz+0.5, cx, cy+0.5, cz+0.5),
        }

    if dy == 1:
        return {
            (cx-0.5, cy, cz-0.5, cx+0.5, cy, cz-0.5),
            (cx-0.5, cy, cz-0.5, cx-0.5, cy, cz+0.5),
            (cx-0.5, cy, cz+0.5, cx+0.5, cy, cz+0.5),
            (cx+0.5, cy, cz-0.5, cx+0.5, cy, cz+0.5),
        }

    if dz == 1:
        return {
            (cx-0.5, cy-0.5, cz, cx+0.5, cy-0.5, cz),
            (cx-0.5, cy-0.5, cz, cx-0.5, cy+0.5, cz),
            (cx-0.5, cy+0.5, cz, cx+0.5, cy+0.5, cz),
            (cx+0.5, cy-0.5, cz, cx+0.5, cy+0.5, cz),
        }

def boundary_3(cube):
    """
    returns 6 pairs of endpoints,
    represting faces for a given cube center position
    """
    x, y, z = cube
    # return {
    #     (x-0.5, y, z, x+0.5, y, z),
    #     (x, y-0.5, z, x, y+0.5, z),
    #     (x, y, z-0.5, x, y, z+0.5),
    #     (x+0.5, y, z, x+1.5, y, z),
    #     (x, y+0.5, z, x, y+1.5, z),
    #     (x, y, z+0.5, x, y, z+1.5),
    # }
    return {
        (x-1.0, y, z, x, y, z),
        (x, y, z, x+1.0, y, z),
        (x, y-1.0, z, x, y, z),
        (x, y, z, x, y+1.0, z),
        (x, y, z-1.0, x, y, z),
        (x, y, z, x, y, z+1.0),
    }

def generate_boundary(dim: int, cell):
    """
    Generic boundary for a single cell of given dimension.

    Returns an iterable of lower-dimensional cells representing the boundary.
    - dim == 3: cell is a cube center -> returns faces (as links endpoints)
    - dim == 2: cell is a face (link endpoints) -> returns four links in G1
    - dim == 1: cell is a link -> returns its two endpoint vertices
    - dim == 0: returns empty set
    """
    if dim <= 0:
        return set()
    if dim == 1:
        return boundary_1(cell)
    if dim == 2:
        return boundary_2(cell)
    if dim == 3:
        return boundary_3(cell)
    raise ValueError(f"Unsupported dimension for boundary: {dim}")


# --- chains and general boundary operator ---
def n_chain(cells: Iterable[Any], coeff: int = 1) -> Dict[Any, int]:
    """
    Create an n-chain as a mapping from cell -> integer coefficient.

    Example:
        c = n_chain([(0,0,0), (1,0,0)], coeff=1)
    """
    chain = defaultdict(int)
    for cell in cells:
        chain[cell] += coeff
    return dict(chain)


def _accumulate_boundary(target: Dict[Any, int], boundary_elems: Iterable[Any], coeff: int = 1):
    for b in boundary_elems:
        target[b] = target.get(b, 0) + coeff


def boundary(chain: Dict[Any, int], dim: int, mod2: bool = False) -> Dict[Any, int]:
    """
    General boundary operator on a chain.

    Parameters:
        chain: mapping cell -> coefficient (integers)
        dim: dimension of cells in `chain` (e.g., 3 for cubes, 2 for faces, 1 for links, 0 for vertices)
        mod2: if True, reduce coefficients modulo 2 (useful for Z_2 homology)

    Returns:
        A mapping representing the (dim-1)-chain which is the boundary of the input chain.

    Notes:
        - This function uses the specific helpers `boundary_3`, `boundary_2`, `boundary_1` defined above.
        - For `dim == 0` the boundary is the zero chain (empty dict).
    """
    res = {}
    if dim <= 0:
        return {}

    for cell, coeff in chain.items():
        if coeff == 0:
            continue
        if dim == 3:
            b_elems = generate_boundary(3, cell)
        elif dim == 2:
            b_elems = generate_boundary(2, cell)
        elif dim == 1:
            b_elems = generate_boundary(1, cell)
        else:
            raise ValueError(f"Unsupported dimension: {dim}")

        _accumulate_boundary(res, b_elems, coeff)

    if mod2:
        # reduce coefficients modulo 2 and remove zeros
        res = {k: v % 2 for k, v in res.items() if (v % 2) != 0}
    else:
        # remove zero coefficients
        res = {k: v for k, v in res.items() if v != 0}

    return res


def chain_add(a: Dict[Any, int], b: Dict[Any, int], mod2: bool = False) -> Dict[Any, int]:
    """
    Add two chains (a + b). Returns a new chain mapping.
    """
    res = dict(a)
    for k, v in b.items():
        res[k] = res.get(k, 0) + v
    if mod2:
        res = {k: v % 2 for k, v in res.items() if (v % 2) != 0}
    else:
        res = {k: v for k, v in res.items() if v != 0}
    return res


def _get_dual_node_coordinates(G):
    dual_nodes = [(n, G.nodes[n]["pos"]) for n in G if G.nodes[n].get("kind") == "dual"]
    return dual_nodes

def _get_dual_node_coordinates_with_links(G):
    # If you also want the underlying dual link endpoints you stored:
    dual_nodes_with_links = [(n, G.nodes[n]["pos"], G.nodes[n]["link"])
                            for n in G if G.nodes[n].get("kind") == "dual"]
    return dual_nodes_with_links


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
    assert s2 >= 4, "s2 must be at least 4 for codes to be well-defined."
    width_per_qubit = s1 // N
    qubits_index_coordinates = []
    if s2 % 2 == 0:
        for i in range(N):
            qubits_index_coordinates.append((i, [width_per_qubit * i, s2//4-1]))
            qubits_index_coordinates.append((i, [width_per_qubit * i, 3*s2//4]))
        return qubits_index_coordinates 
    else:
        for i in range(N):
            qubits_index_coordinates.append((i, [width_per_qubit * i, s2//4]))
            qubits_index_coordinates.append((i, [width_per_qubit * i, 3*s2//4]))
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
    y = s2//2 -0.5
    unchecked_face = [(x-0.5, y, layer), (x+0.5, y, layer)]
    i=0
    while i < 1:
        i += 1
        unchecked_face.append( (x-0.5-i, y, layer + i) )
        unchecked_face.append( (x+0.5+i, y, layer + i) )
    final_face_stabilizer_coor = (x-0.5-i, y, x+0.5+i, y)
    return unchecked_face, final_face_stabilizer_coor, layer + i

def _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit, layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                x1, y1 = coord
                break
    if s2%2 != 0:
        y1 = s2//4
        y2 = 3*s2//4
    else:
        y1 = s2//4-1
        y2 = 3*s2//4
    unchecked_vertex = [(x1, y1, layer), (x1, y2, layer)]
    y_upper = max(y1, y2)
    y_lower = min(y1, y2)
    i=0
    while y_upper - y_lower > 1:
        i += 1
        y_upper -= 1
        y_lower += 1
        unchecked_vertex.append( (x1, y_upper, layer + i) )
        unchecked_vertex.append( (x1, y_lower, layer + i) )
    return unchecked_vertex, layer + i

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
    ty = s2//4
    x1, y1, x2, y2 = final_face_stabilizer_coor
    x_bigger = max(x1, x2)
    x_smaller = min(x1, x2)
    y = y1
    y_moving = y2
    unchecked_face = []
    i=0
    sep_x = abs(tx - cx)
    if tx > cx:
        unchecked_face.append( (x_smaller, y, layer) )
        unchecked_face.append( (x_bigger, y_moving, layer) )
        while i < sep_x:
            i += 1
            x_bigger += 1
            unchecked_face.append( (x_smaller, y, layer + i) )
            unchecked_face.append( (x_bigger, y_moving, layer + i) )
        for j in range(int(y - ty) + 2):
            i += 1
            y_moving -= 1
            unchecked_face.append( (x_smaller, y, layer + i) )
            unchecked_face.append( (x_bigger, y_moving, layer + i) )
        for j in range(3):
            x_bigger -= 1
            i += 1
            unchecked_face.append( (x_smaller, y, layer + i) )
            unchecked_face.append( (x_bigger, y_moving, layer + i) )
        for j in range(int(y - ty) + 2):
            i += 1
            y_moving += 1
            unchecked_face.append( (x_smaller, y, layer + i) )
            unchecked_face.append( (x_bigger, y_moving, layer + i) )
        count = 0
        while count < sep_x-3:
            count += 1
            i += 1
            x_bigger -= 1
            unchecked_face.append( (x_smaller, y, layer + i) )
            unchecked_face.append( (x_bigger, y_moving, layer + i) )
    else:
        unchecked_face.append( (x_bigger, y, layer) )
        unchecked_face.append( (x_smaller, y_moving, layer) )
        while i < sep_x:
            i += 1
            x_smaller -= 1
            unchecked_face.append( (x_bigger, y, layer + i) )
            unchecked_face.append( (x_smaller, y_moving, layer + i) )
        for j in range(int(y - ty) + 2):
            i += 1
            y_moving -= 1
            unchecked_face.append( (x_bigger, y, layer + i) )
            unchecked_face.append( (x_smaller, y_moving, layer + i) )
        for j in range(3):
            x_smaller += 1
            i += 1
            unchecked_face.append( (x_bigger, y, layer + i) )
            unchecked_face.append( (x_smaller, y_moving, layer + i) )
        for j in range(int(y - ty) + 2):
            i += 1
            y_moving += 1
            unchecked_face.append( (x_bigger, y, layer + i) )
            unchecked_face.append( (x_smaller, y_moving, layer + i) )
        count = 0
        while count < sep_x-3:
            count += 1
            i += 1
            x_smaller += 1
            unchecked_face.append( (x_bigger, y, layer + i) )
            unchecked_face.append( (x_smaller, y_moving, layer + i) )

    return unchecked_face, layer + i


def _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit, layer = 0):
    qubits_index_coordinates = _MBQC_arangement_of_qubits(s1, s2, N)
    for idx, coord in qubits_index_coordinates:
            if idx == control_qubit:
                x1, y1 = coord
                break
    if s2 % 2 != 0:
        y1 = s2//4
        y2 = 3*s2//4
    else:
        y1 = s2//4 - 1
        y2 = 3*s2//4
    y_current_upper = s2//2
    y_current_lower = s2//2-1
    unchecked_vertex = [(x1, y_current_lower, layer), (x1, y_current_upper, layer)]
    y_upper = max(y1, y2)
    y_lower = min(y1, y2)
    i=0
    while y_current_upper < y_upper:
        i += 1
        y_current_upper += 1
        y_current_lower -= 1
        unchecked_vertex.append( (x1, y_current_upper, layer + i) )
        unchecked_vertex.append( (x1, y_current_lower, layer + i) )
    return unchecked_vertex, layer + i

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
    while x_larger > x_smaller:
        unchecked_face.append( (x_larger, y1, layer) )
        unchecked_face.append( (x_smaller, y2, layer) )
        x_larger -= 1
        x_smaller += 1
        layer += 1
    
    return unchecked_face, layer+1

def _Extend_unmeasured_stabilizers(unchecked_stabilizers, old_layer = 0, new_layer = 1):
    extend_unchecked_stabilizers = []
    x, y = unchecked_stabilizers
    for i in range(old_layer, new_layer):
        extend_unchecked_stabilizers.append( (x, y, i) )
    return extend_unchecked_stabilizers
    


def _MBQC_Logical_CNOT(s1:int, s2:int, N:int, control_qubit:int, target_qubit:int, init_layer = 0):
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
        cy2 = 3*s2//4
        cy1 = s2//4
    else:
        cy2 = 3*s2//4
        cy1 = s2//4-1
    unchecked_stabilizers = []

    # The first competing operations: closing the control qubits, wait for 3 steps

    unchecked_vertex1, new_layer = _close_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked_stabilizers.extend(unchecked_vertex1)
    layer_competing1 = new_layer+2

    # The second competing operations: opening CNOT face qubits, move it around the target and then closing the CNOT face qubits.
    unchecked_face1, final_face_stabilizer_coor, new_layer = _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers(s1, s2, N, control_qubit=control_qubit, layer=init_layer)
    unchecked_stabilizers.extend(unchecked_face1)
    layer = new_layer
    unchecked_face2, new_layer = _move_CNOT_face_qubit_around_target_qubit(s1, s2, N, final_face_stabilizer_coor=final_face_stabilizer_coor, control_qubit=control_qubit, target_qubit=target_qubit, layer=layer)
    unchecked_stabilizers.extend(unchecked_face2)
    layer = new_layer
    layer_competing2 = new_layer

    if layer_competing1 >= layer_competing2:
        layer = layer_competing1
        # The first competing operations: closing the control qubits
        x1, y1, x2, y2 = final_face_stabilizer_coor
        extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((x1, y1), old_layer=layer_competing2, new_layer=layer_competing1)
        unchecked_stabilizers.extend(extended_unchecked_stabilizers)
        extended_unchecked_stabilizers += _Extend_unmeasured_stabilizers((x2, y2), old_layer=layer_competing2, new_layer=layer_competing1)
        unchecked_stabilizers.extend(extended_unchecked_stabilizers)

        # The second competing operations: opening the control qubits
        unchecked_vertex2, new_layer = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit = control_qubit, layer=layer)
        unchecked_stabilizers.extend(unchecked_vertex2)
        unchecked_face2, new_layer = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer=layer)
        unchecked_stabilizers.extend(unchecked_face2)
    elif layer_competing1 < layer_competing2:
        unchecked_vertex2, layer_open_final_logical = _open_1_vertex_logical_qubit_by_vertex_stabilizer(s1, s2, N, control_qubit = control_qubit, layer=layer_competing1)
        unchecked_stabilizers.extend(unchecked_vertex2)
        unchecked_face2, layer_close_CNOT = _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers(final_face_stabilizer_coor, layer=layer_competing2)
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
            extended_unchecked_stabilizers = _Extend_unmeasured_stabilizers((cx1, cy1), old_layer=0, new_layer=layer)
            unchecked_stabilizers.extend(extended_unchecked_stabilizers)
    return unchecked_stabilizers, layer

# NOTE: The earlier duplicate ``MBQC_3D_cluster_state`` defined here was a
# half-finished copy of the canonical class. It was missing ``Id`` entirely
# (the body that should have lived in ``def Id`` ended up dangling at
# ``__init__`` scope, double-appending the layer-0 stabilizers), and any
# call to ``model.Id(0)`` on it raised ``AttributeError``. The active class
# lives in ``utils.MBQC_model_with_decoding`` — import it from there.