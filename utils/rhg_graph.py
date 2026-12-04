"""RHG cluster-state lattice / graph construction.

Builds the 3D Raussendorf-Harrington-Goyal cluster state as a networkx graph:
`generate_RHG_graph` (plain block of s1 x s2 x s3 unit cells) and
`generate_RHG_graph_with_MBQC_circuit` (lattice with the defect tubes /
dislocations dictated by an MBQC gate model). Also the 2D `generate_surface_code`
and the geometry predicates `link_midpoint` / `in_window`.

Conventions: primal vertices at integer (x,y,z), primal qubits on midpoints of
primal links; dual everything shifted by (0.5,0.5,0.5). See utils/README.md.
"""

import networkx as nx
import numpy as np
from .cell_complex import generate_cells

def link_midpoint(link):
    x1, y1, z1, x2, y2, z2 = link
    return ((x1 + x2) / 2,
            (y1 + y2) / 2,
            (z1 + z2) / 2)

def in_window(p, s1, s2, s3, eps=1e-9):
    x, y, z = p
    return (
        -eps <= x <= s1 + eps and
        -eps <= y <= s2 + eps and
        -eps <= z <= s3 + eps
    )

def generate_surface_code(s1, s2):
    """
    Returns: Graph for which: the nodes are the positions of primal and dual qubits, and edges represent CZ gates.
    nodes have two attributes: 'type' (primal or dual) and 'pos' (x,y,z coordinates)
    """

    G = nx.Graph()
    node_counter = 0
    s3 = 1

    # Primal links
    p_sites = generate_cells(dim=0,s1=s1, s2=s2, s3=s3, pad=1, shift=(0, 0, 0))
    p_links = generate_cells(dim=1, points=p_sites) # here the primal qubits are

    for link in p_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3) and np.isclose(mp[2],0.0):
            G.add_node(
                node_counter,
                pos=mp,
                kind="primal"
            )
            node_counter += 1

    # Dual links (shifted by (0.5,0.5,0.5))
    d_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, pad=1, shift=(0.5, 0.5, 0.5))
    d_links = generate_cells(dim=1, points=d_sites)

    for link in d_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3) and np.isclose(mp[2],0.0):
            G.add_node(
                node_counter,
                pos=mp,
                kind="dual"
            )
            node_counter += 1

    # Nearest-neighbour edges among all nodes
    nodes = list(G.nodes(data=True))
    pos = {n: d["pos"][0:2] for n, d in nodes}

    for i, (u, _) in enumerate(nodes):
        for v, _ in nodes[i + 1:]:
            if np.linalg.norm(
                np.array(pos[u]) - np.array(pos[v])
            ) <= 0.51:
                G.add_edge(u, v) # its supid buti it works, optimize when time allows

    return G

def generate_RHG_graph(s1, s2, s3, N=1, MBQC=None):

    """
    Returns: Graph for which: the nodes are the positions of primal and dual qubits, and edges represent CZ gates.
    nodes have two attributes: 'type' (primal or dual) and 'pos' (x,y,z coordinates)

    If ``MBQC`` is provided and exposes ``get_defect_tubes_primal/dual``, the
    corresponding tube-qubits are punctured out of the lattice. Callers that
    don't need defect punching can leave ``MBQC=None``.
    """

    G = nx.Graph()
    node_counter = 0

    # Primal links
    p_sites = generate_cells(dim=0,s1=s1, s2=s2, s3=s3, pad=1, shift=(0, 0, 0))
    p_links = generate_cells(dim=1, points=p_sites) # here the primal qubits are

    for link in p_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3):
            G.add_node(
                node_counter,
                pos=mp,
                kind="primal",
                link=link
            )
            node_counter += 1

    # Dual links (shifted by (0.5,0.5,0.5))
    d_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, pad=1, shift=(0.5, 0.5, 0.5))
    d_links = generate_cells(dim=1, points=d_sites)

    for link in d_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3):
            G.add_node(
                node_counter,
                pos=mp,
                kind="dual",
                link=link
            )
            node_counter += 1

    # Puncture the 3D lattice with defect tubes to encode the logical qubits
    from .MBQC_model_with_decoding import _MBQC_arangement_of_qubits
    coords = _MBQC_arangement_of_qubits(s1, s2, N)
    defect_vertices = set()
    for idx, c in coords:
        defect_vertices.add((c[0], c[1]))
        
    nodes_to_remove = []
    # Gate-specific defect geometry is added here.

    for node, d in G.nodes(data=True):
        x, y, z = d['pos']
        # Primal vertices at the defect XY coordinates must be removed
        if np.isclose(x % 1, 0) and np.isclose(y % 1, 0):
            if (int(round(x)), int(round(y))) in defect_vertices:
                nodes_to_remove.append(node)


    if MBQC is not None and hasattr(MBQC, "get_defect_tubes_dual"):
        dual_t = MBQC.get_defect_tubes_dual()
        for qid, pts in dual_t.items():
            for p in pts:
                # p is (x, y, z)
                # find closest node
                for node, d in G.nodes(data=True):
                    px, py, pz = d['pos']
                    if np.isclose(px, p[0]) and np.isclose(py, p[1]) and np.isclose(pz, p[2]):
                        nodes_to_remove.append(node)

    if MBQC is not None and hasattr(MBQC, "get_defect_tubes_primal"):
        primal_t = MBQC.get_defect_tubes_primal()
        for qid, pts in primal_t.items():
            for p in pts:
                for node, d in G.nodes(data=True):
                    px, py, pz = d['pos']
                    if np.isclose(px, p[0]) and np.isclose(py, p[1]) and np.isclose(pz, p[2]):
                        nodes_to_remove.append(node)

    G.remove_nodes_from(nodes_to_remove)


    # Nearest-neighbour edges among all nodes
    nodes = list(G.nodes(data=True))
    pos = {n: d["pos"] for n, d in nodes}

    for i, (u, _) in enumerate(nodes):
        for v, _ in nodes[i + 1:]:
            if np.linalg.norm(
                np.array(pos[u]) - np.array(pos[v])
            ) <= 0.51:
                G.add_edge(u, v) # its supid buti it works, optimize when time allows

    return G


def generate_RHG_graph_with_MBQC_circuit(s1, s2, N=1, MBQC=None):
    
    """
    Returns: Graph for which: the nodes are the positions of primal and dual qubits, and edges represent CZ gates.
    nodes have two attributes: 'type' (primal or dual) and 'pos' (x,y,z coordinates)
    """
    N = MBQC.N

    # Dislocation Hadamard (paper §4.1.2 + Fig-6 braid-back): the lattice
    # is built by the dedicated hcut builder. Nodes
    # carry pos/kind plus the pre/f attributes the pattern and readout
    # use (outputs = the displaced image of the pre-s3 plane).
    _dl = getattr(MBQC, "_dislocation", None)
    if _dl is not None:
        import sys as _sys
        import os as _os
        _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from .dislocation_lattice import build_dislocation_lattice_hcut
        s3 = MBQC.layer
        tubes = []
        for t in _dl["tubes"]:
            cx, cy, zlo, zhi = t
            tubes.append((cx, cy, zlo, s3 if zhi is None else zhi))
        if _dl.get("variant") != "bothstrands":
            # midline template: the upper hole is a full-height material
            # column. The bothstrands variant converts BOTH strands, so its
            # upper home column is already an explicit tube above z_move.
            tubes.append(_dl["partner_full"])
        tgt = _dl["target"]
        for i, c in MBQC.qubits_index_coordinates:
            if i != tgt:
                tubes.append((c[0], c[1]))
        # Stacked second dislocation (H·H = Id): thresholds are
        # frame-POSITION values (frame-integer − 1/2).
        _st = _dl.get("stack2_yz")
        G = build_dislocation_lattice_hcut(
            s1, s2, s3, y_L=_dl["y_L"], z_c=_dl["z_c"], w=_dl["w"],
            tube_columns=tubes, core_mode="keep-stretched",
            x_slab=_dl["x_slab"],
            stack2=(_st[0] - 0.5, _st[1] - 0.5) if _st else None)
        return G

    # Rebit phase gate S (paper §4.2.2): the composite
    # braid#1 -> dislocation-H on the I/R rebit -> braid#2. Same hcut lattice
    # as the dislocation-H (the H lives on the V-encoded I/R rebit); the extra
    # braid worldlines are carried as tube columns. The emitter's tube list is
    # identical (modulo None==z_top) to the stim-verified geometry, so the
    # builder call mirrors the _dislocation branch exactly. No-op unless
    # the model sets `_s_rebit`; every other gate leaves it unset.
    _sr = getattr(MBQC, "_s_rebit", None)
    if _sr is not None:
        from .dislocation_lattice import build_dislocation_lattice_hcut
        s3 = MBQC.layer
        tubes = []
        for t in _sr["tubes"]:
            if len(t) == 2:
                cx, cy = t
                zlo, zhi = 0, None
            else:
                cx, cy, zlo, zhi = t
            tubes.append((cx, cy, zlo, s3 if zhi is None else zhi))
        G = build_dislocation_lattice_hcut(
            s1, s2, s3, y_L=_sr["y_L"], z_c=_sr["z_c"], w=_sr["w"],
            tube_columns=tubes, core_mode="keep-stretched",
            x_slab=_sr["x_slab"])
        return G

    # Mixed-sublattice braided CNOT (paper Fig-4 /
    # verification/rebit_s_mixed_braid.py):
    # a both-sector coherent CNOT whose control is F-encoded (dual open
    # worldline) and target V-encoded (primal hole); the control's lower
    # worldline winds the target hole once. Built by the generic tube
    # puncturer (`build_dislocation_lattice` with `y_d=None` = plain
    # lattice) so the exact stim-verified geometry is reused. No-op unless
    # the model sets `_mixed_cnot`; every validated gate leaves it unset.
    _mc = getattr(MBQC, "_mixed_cnot", None)
    if _mc is not None:
        import sys as _sys, os as _os
        _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from .dislocation_lattice import build_dislocation_lattice
        G = build_dislocation_lattice(
            s1, s2, MBQC.layer, y_d=None, tube_columns=_mc["tubes"])
        return G

    G = nx.Graph()
    node_counter = 0

    # Primal links
    s3 = MBQC.layer
    # Gated half-cell extension (paper §4.1.1 global Hadamard): "extending
    # the measurement pattern by half a unit cell corresponds to carrying
    # out one global Hadamard". Raising the window bound by 0.5 adds the
    # dual xy-link plane at z=s3+0.5 and the primal z-links spanning
    # s3 -> s3+1 (midpoints at s3+0.5) — the qubits of the H-conjugated
    # (dual-plane) 2D code. No-op unless the model sets
    # `_half_cell_extension = True`; every validated gate leaves it unset.
    s3_win = s3 + (0.5 if getattr(MBQC, "_half_cell_extension", False) else 0.0)
    p_sites = generate_cells(dim=0,s1=s1, s2=s2, s3=s3, pad=1, shift=(0, 0, 0))
    p_links = generate_cells(dim=1, points=p_sites) # here the primal qubits are

    for link in p_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3_win):
            G.add_node(
                node_counter,
                pos=mp,
                kind="primal",
                link=link
            )
            node_counter += 1

    # Dual links (shifted by (0.5,0.5,0.5))
    d_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, pad=1, shift=(0.5, 0.5, 0.5))
    d_links = generate_cells(dim=1, points=d_sites)

    for link in d_links:
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3_win):
            G.add_node(
                node_counter,
                pos=mp,
                kind="dual",
                link=link
            )
            node_counter += 1

    # Puncture the 3D lattice with defect tubes to encode the logical qubits
    # Build per-(x,y) set of active z-layers from vertex-type left_out_stabilizers.
    # A defect at (x, y, z) removes the z-axis primal link from layer z to z+1,
    # whose midpoint node sits at position (x, y, z + 0.5).
    from collections import defaultdict
    coords = MBQC.get_left_out_stabilizers()
    defect_z_ranges = {"V": defaultdict(set), "F": defaultdict(set)}
    for x, y, z, Type, q_id, q_pos in coords:
        if Type == "V":
            defect_z_ranges["V"][(int(round(x)), int(round(y)))].add(int(round(z)))
        elif Type == "F":
            defect_z_ranges["F"][(x, y)].add(int(round(z))) # x,y are half-integers
        
    nodes_to_remove = []
    # Gate-specific defect geometry is added here.

    for node, d in G.nodes(data=True):
        x, y, z = d['pos']
        # Primal nodes (z-axis links) have integer x, y and half-integer z
        if np.isclose(x % 1, 0) and np.isclose(y % 1, 0):
            xy = (int(round(x)), int(round(y)))
            if xy in defect_z_ranges["V"]:
                # Link midpoint at z means link spans z-0.5 to z+0.5;
                # it corresponds to defect layer z_floor = floor(z)
                z_floor = int(round(z - 0.5))
                if z_floor in defect_z_ranges["V"][xy]:
                    nodes_to_remove.append(node)
        
        # Dual nodes (z-axis links) have half-integer x, y and integer z
        elif np.isclose(x % 1, 0.5) and np.isclose(y % 1, 0.5):
            xy = (x, y) # half-integers
            if xy in defect_z_ranges["F"]:
                z_int = int(round(z))
                if z_int in defect_z_ranges["F"][xy]:
                    nodes_to_remove.append(node)
                

    # State injection (paper App. A.1 / Fig. 12; `inject_state`): the
    # qubit's defect pair is created as a U — the bottom-connector y-link
    # node(s) at z=0 are part of the defect and are REMOVED, exactly as in
    # the stim-verified geometry (verification/magic_injection.py builds
    # the same U via tube_columns). The one-qubit gap q* is NOT removed:
    # it stays in the lattice and the measurement pattern measures it in
    # the injection basis. No-op unless the model sets `_injections`.
    _inj = getattr(MBQC, "_injections", None)
    if _inj:
        for _spec in _inj.values():
            for _cpos in _spec["connector"]:
                for node, d in G.nodes(data=True):
                    _p = d['pos']
                    if (np.isclose(_p[0], _cpos[0])
                            and np.isclose(_p[1], _cpos[1])
                            and np.isclose(_p[2], _cpos[2])):
                        nodes_to_remove.append(node)

    if hasattr(MBQC, "get_defect_tubes_dual"):
        dual_t = MBQC.get_defect_tubes_dual()
        for qid, pts in dual_t.items():
            for p in pts:
                # p is (x, y, z)
                # find closest node
                for node, d in G.nodes(data=True):
                    px, py, pz = d['pos']
                    if np.isclose(px, p[0]) and np.isclose(py, p[1]) and np.isclose(pz, p[2]):
                        nodes_to_remove.append(node)
                        
    if hasattr(MBQC, "get_defect_tubes_primal"):
        primal_t = MBQC.get_defect_tubes_primal()
        for qid, pts in primal_t.items():
            for p in pts:
                for node, d in G.nodes(data=True):
                    px, py, pz = d['pos']
                    if np.isclose(px, p[0]) and np.isclose(py, p[1]) and np.isclose(pz, p[2]):
                        nodes_to_remove.append(node)
                        
    G.remove_nodes_from(nodes_to_remove)

    # Regional half-cell trim (per-qubit Hadamard_halfcell, paper §4.1.2):
    # the +0.5 window extension is kept only over the slab region
    # R = [xlo, xhi]; outside R the lattice top stays at z=s3, producing
    # the stepped readout surface (mesa). No-op unless the model sets
    # `_half_cell_region`; the global Hadamard_global_halfcell leaves it
    # unset and keeps the full extended plane.
    _hc_region = getattr(MBQC, "_half_cell_region", None)
    if _hc_region is not None:
        _xlo, _xhi = _hc_region
        G.remove_nodes_from([
            n for n, d in G.nodes(data=True)
            if d["pos"][2] > s3 + 1e-6
            and not (_xlo <= d["pos"][0] <= _xhi)])

    # Nearest-neighbour edges among all nodes. cKDTree query_pairs(0.51)
    # returns exactly the pairs at Euclidean distance <= 0.51, the same set
    # as an O(n^2) double loop (lattice distances are 0.5, 1.0, ..., so any
    # cutoff in (0.5, 0.707) selects the same set), but ~50x faster on the
    # ~2000-node graphs the Hadamard slabs produce.
    from scipy.spatial import cKDTree
    node_list = list(G.nodes())
    if node_list:
        pts = np.array([G.nodes[n]["pos"] for n in node_list], dtype=float)
        tree = cKDTree(pts)
        for i, j in tree.query_pairs(0.51):
            G.add_edge(node_list[i], node_list[j])

    # Gated dislocation/twist hook for the physical V->F Hadamard. Applied
    # INSIDE graph construction so that EVERY call (incl. the separate
    # measurement-pattern build in get_measurement_pattern_from_MBQC_model)
    # sees the same reduced/rewired graph — node IDs are assigned before this
    # runs, so removals/edge-rewires stay consistent across calls. The hook may
    # remove nodes (cut the dislocation z-links, locally-normal), reposition
    # nodes, and/or add fusion edges across the slit W. No-op unless the model
    # sets `_twist_fn`; every validated gate leaves it unset.
    _twist_fn = getattr(MBQC, "_twist_fn", None)
    if _twist_fn is not None:
        _twist_fn(G, MBQC)

    return G

