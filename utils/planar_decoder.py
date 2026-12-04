"""Layer-wise 2D planar surface-code decoding + direct 3D decoding.

The 2D planar matching graph (`build_planar_surface_code`), syndrome
classification (`classify_and_build_syndromes*`), layer-wise decoders
(`decode_MBQC_layerwise*`), logical-error-rate estimators, and the standalone
3D RHG decoder (`build_3d_rhg_lattice` / `decode_from_3d_syndromes`).
Used by the notebooks and older experiments; the production pipeline in
utils/pipeline.py builds its own matchers.
"""

import numpy as np
import matplotlib.pyplot as plt
import pymatching
from scipy.sparse import csc_matrix
from .cluster_model import (
    MBQC_3D_cluster_state,
)
from .gate_geometry import (
    _MBQC_Logical_Pauli_on_qubit,
    _MBQC_arangement_of_qubits,
)
from .rhg_graph import (
    generate_RHG_graph,
)

def build_planar_surface_code(s1: int, s2: int, N: int):
    """
    Build parity check matrices and N logical operators for an MBQC defect-encoded
    planar surface code on an s1×s2 Cartesian grid.

    Grid convention
    ---------------
    Vertices:         integer (x, y),  x ∈ [0, s1],  y ∈ [0, s2]
    Horizontal edges: h(x,y) = (x,y)–(x+1,y),  x ∈ [0,s1-1],  y ∈ [0,s2]
    Vertical edges:   v(x,y) = (x,y)–(x,y+1),  x ∈ [0,s1],    y ∈ [0,s2-1]

    Stabilisers
    -----------
    H_V  (Z-type, detect X errors):
        Vertex stars for x ∈ [1, s1-1], excluding both anchor vertices of each
        logical qubit (forming the defect holes that encode each qubit).
    H_F  (X-type, detect Z errors):
        All s1×s2 face plaquettes (weight-4 each; PyMatching treats boundary
        weight-1 columns as edges to the virtual boundary node automatically).

    Logical operators
    -----------------
    logical_X[i]  (X̄_i): coboundary (star) of the top anchor of qubit i.
                          Commutes with H_F, anticommutes with logical_Z[i].
                          Use as faults_matrix for the H_F decoder.
    logical_Z[i]  (Z̄_i): vertical chain of edges from bottom anchor to top anchor.
                          Commutes with H_V, anticommutes with logical_X[i].
                          Use as faults_matrix for the H_V decoder.

    Returns
    -------
    H_V            : csc_matrix,  shape (nV, Nq)
    H_F            : csc_matrix,  shape (nF, Nq)
    logical_X      : uint8 ndarray, shape (N, Nq)  — faults_matrix for H_F decoder
    logical_Z      : uint8 ndarray, shape (N, Nq)  — faults_matrix for H_V decoder
    Nq             : int
    defect_vertices: set of (x, y) tuples removed from H_V
    edge_to_id     : callable (x1,y1,x2,y2) → qubit index, or -1 if out of bounds
    """
    num_h = s1 * (s2 + 1)
    num_v = (s1 + 1) * s2
    Nq    = num_h + num_v

    def h_id(x, y): return int(x * (s2 + 1) + y)
    def v_id(x, y): return int(num_h + x * s2 + y)

    def edge_to_id(x1, y1, x2, y2):
        if y1 == y2:
            xmin = min(x1, x2)
            if 0 <= xmin < s1 and 0 <= y1 <= s2:
                return h_id(xmin, y1)
        else:
            ymin = min(y1, y2)
            if 0 <= x1 <= s1 and 0 <= ymin < s2:
                return v_id(x1, ymin)
        return -1

    coords = _MBQC_arangement_of_qubits(s1, s2, N)

    # Both anchor vertices of each qubit become holes in H_V
    defect_vertices: set = set()
    for idx, c in coords:
        defect_vertices.add((c[0], c[1]))

    # ── H_V ─────────────────────────────────────────────────────────────────
    vertex_list = [
        (x, y)
        for x in range(0, s1 + 1)
        for y in range(0, s2 + 1)
        if (x, y) not in defect_vertices
    ]
    nV = len(vertex_list)
    vid_map = {v: i for i, v in enumerate(vertex_list)}

    H_V = np.zeros((nV, Nq), dtype=np.uint8)
    for (x, y), row in vid_map.items():
        for dx, dy in [(-1, 0), (+1, 0), (0, -1), (0, +1)]:
            qid = edge_to_id(x, y, x + dx, y + dy)
            if qid >= 0:
                H_V[row, qid] = 1

    # ── H_F ─────────────────────────────────────────────────────────────────
    face_list = [(x, y) for x in range(s1) for y in range(s2)]
    nF = len(face_list)
    fid_map = {f: i for i, f in enumerate(face_list)}

    H_F = np.zeros((nF, Nq), dtype=np.uint8)
    for (x, y), row in fid_map.items():
        H_F[row, h_id(x,     y    )] = 1
        H_F[row, h_id(x,     y + 1)] = 1
        H_F[row, v_id(x,     y    )] = 1
        H_F[row, v_id(x + 1, y    )] = 1

    # ── Logical operators ────────────────────────────────────────────────────
    logical_X = np.zeros((N, Nq), dtype=np.uint8)
    logical_Z = np.zeros((N, Nq), dtype=np.uint8)

    for i in range(N):
        for edge in _MBQC_Logical_Pauli_on_qubit(i, coords, gate="X"):
            qid = edge_to_id(*edge)
            if qid >= 0:
                logical_X[i, qid] = 1
        for edge in _MBQC_Logical_Pauli_on_qubit(i, coords, gate="Z"):
            qid = edge_to_id(*edge)
            if qid >= 0:
                logical_Z[i, qid] = 1

    return csc_matrix(H_V), csc_matrix(H_F), logical_X, logical_Z, Nq, defect_vertices, edge_to_id


# ══════════════════════════════════════════════════════════════════════════════
# Helper: convert qubit index → human-readable edge label
# ══════════════════════════════════════════════════════════════════════════════

def _qubit_id_to_label(q, s1, s2, return_type: str = "p"):
    """Return a readable string like 'H-edge (2,3)→(3,3)' for a qubit index."""
    """
    return_type = "p" for points, "e" for edges
    """
    num_h = s1 * (s2 + 1)
    if return_type == "p":
        if q < num_h:
            x, y = divmod(q, s2 + 1)
            #return f"H-edge ({x},{y})→({x+1},{y})"
            return (x+0.5, y)
        else:
            x, y = divmod(q - num_h, s2)
            #return f"V-edge ({x},{y})→({x},{y+1})"
            return (x, y+0.5)
    elif return_type == "e":
        if q < num_h:
            x, y = divmod(q, s2 + 1)
            return (x, y, x+1, y)
        else:
            x, y = divmod(q - num_h, s2)
            return (x, y, x, y+1)
        


# ══════════════════════════════════════════════════════════════════════════════
# Helper: classify coordinates and build syndrome vectors
# ══════════════════════════════════════════════════════════════════════════════

def classify_and_build_syndromes(unchecked_coords, s1, s2, N,
                                 vid_map, fid_map, defect_vertices):
    """
    Given a list of (x, y, stab_type) unchecked stabilizer entries, use the
    explicit stab_type tag ("V" or "F") to build binary syndrome vectors.

    Parameters
    ----------
    unchecked_coords : list of (x, y, stab_type) tuples
        stab_type is "V" (vertex / Z-stabilizer removed) or
                     "F" (face / X-stabilizer removed).
    s1, s2, N        : grid dimensions and number of logical qubits
    vid_map          : dict (x,y) → row index in H_V
    fid_map          : dict (x,y) → row index in H_F  (uses integer face key (x,y)
                        where face centre is at (x+0.5, y+0.5))
    defect_vertices  : set of (x,y) vertex positions removed from H_V

    Returns
    -------
    syndrome_V : uint8 ndarray, shape (nV,)
    syndrome_F : uint8 ndarray, shape (nF,)
    """
    nV = len(vid_map)
    nF = len(fid_map)
    syndrome_V = np.zeros(nV, dtype=np.uint8)
    syndrome_F = np.zeros(nF, dtype=np.uint8)

    print("─── Stabilizer Classification ───")
    for entry in unchecked_coords:
        x, y = entry[0], entry[1]
        stype = entry[2] if len(entry) >= 3 else ("V" if x == int(x) and y == int(y) else "F")

        if stype == "V":                           # vertex check
            xi, yi = int(x), int(y)
            if (xi, yi) in defect_vertices:
                print(f"  ({x},{y})  → Vertex [DEFECT HOLE — defines a logical qubit, skipped]")
            elif (xi, yi) in vid_map:
                syndrome_V[vid_map[(xi, yi)]] = 1
                print(f"  ({x},{y})  → Vertex check  [row {vid_map[(xi, yi)]}]")
            else:
                print(f"  ({x},{y})  → Vertex [on rough boundary x=0 or x={s1}, skipped]")

        elif stype == "F":                         # face check
            fx, fy = int(x - 0.5), int(y - 0.5)
            if (fx, fy) in fid_map:
                syndrome_F[fid_map[(fx, fy)]] = 1
                print(f"  ({x},{y})  → Face check    [row {fid_map[(fx, fy)]}]")
            else:
                raise ValueError(
                    f"Face centre ({x},{y}) is outside the grid [0,{s1}]×[0,{s2}].")
        else:
            raise ValueError(
                f"Unknown stab_type '{stype}' for coordinate ({x},{y}).")

    return syndrome_V, syndrome_F


def classify_and_build_syndromes_from_defect_vertices(unchecked_coords, s1, s2, N, vid_map, fid_map, defect_vertices):
    """
    Given a list of (x, y, stab_type) unchecked stabilizer entries, use the
    explicit stab_type tag ("V" or "F") to build binary syndrome vectors.

    Parameters
    ----------
    unchecked_coords : list of (x, y, stab_type) tuples
        stab_type is "V" (vertex / Z-stabilizer removed) or
                     "F" (face / X-stabilizer removed).
    s1, s2, N        : grid dimensions and number of logical qubits
    vid_map          : dict (x,y) → row index in H_V
    fid_map          : dict (x,y) → row index in H_F  (uses integer face key (x,y)
                        where face centre is at (x+0.5, y+0.5))
    defect_vertices  : set of (x,y) vertex positions removed from H_V

    Returns
    -------
    syndrome_V : uint8 ndarray, shape (nV,)
    syndrome_F : uint8 ndarray, shape (nF,)
    """
    nV = len(vid_map)
    nF = len(fid_map)
    syndrome_V = np.zeros(nV, dtype=np.uint8)
    syndrome_F = np.zeros(nF, dtype=np.uint8)
    
    for entry in defect_vertices:
        x, y = entry[0], entry[1]
        stype = entry[2] if len(entry) >= 3 else ("V" if x == int(x) and y == int(y) else "F")

        if stype == "V":                           # vertex check
            xi, yi = int(x), int(y)
            if (xi, yi) in vid_map:
                syndrome_V[vid_map[(xi, yi)]] = 1
                print(f"  ({x},{y})  → Vertex check from defect_vertices [row {vid_map[(xi, yi)]}]")
            '''else:
                print(f"  ({x},{y})  → Vertex [DEFECT HOLE or on rough boundary, skipped]")'''

        elif stype == "F":                         # face check
            fx, fy = int(x - 0.5), int(y - 0.5)
            if (fx, fy) in fid_map:
                syndrome_F[fid_map[(fx, fy)]] = 1
                print(f"  ({x},{y})  → Face check from defect_vertices [row {fid_map[(fx, fy)]}]")
            else:
                raise ValueError(
                    f"Face centre ({x},{y}) is outside the grid [0,{s1}]×[0,{s2}].")
        else:
            raise ValueError(
                f"Unknown stab_type '{stype}' for coordinate ({x},{y}).")

    return syndrome_V, syndrome_F


# ══════════════════════════════════════════════════════════════════════════════
# Noise models
# ══════════════════════════════════════════════════════════════════════════════

def sample_noise(Nq, p, noise_model="depolarizing"):
    """
    Sample a noise instance on Nq physical qubits.

    noise_model
    -----------
    "independent"  : X and Z errors each with probability p (independent).
    "depolarizing" : Depolarizing channel — X, Y, Z each with probability p/3.
                     Y = iXZ contributes to both noise_X and noise_Z.

    Returns
    -------
    noise_X, noise_Z : uint8 ndarrays, shape (Nq,)
    """
    if noise_model == "depolarizing":
        r = np.random.random(Nq)
        noise_X = ((r < p / 3) | ((r >= 2 * p / 3) & (r < p))).astype(np.uint8)
        noise_Z = (((r >= p / 3) & (r < 2 * p / 3)) | ((r >= 2 * p / 3) & (r < p))).astype(np.uint8)
    elif noise_model == "independent":
        noise_X = (np.random.random(Nq) < p).astype(np.uint8)
        noise_Z = (np.random.random(Nq) < p).astype(np.uint8)
    else:
        raise ValueError(f"Unknown noise_model '{noise_model}'. "
                         "Choose 'depolarizing' or 'independent'.")
    return noise_X, noise_Z


# ══════════════════════════════════════════════════════════════════════════════
# Decode from a given list of unchecked stabilizer coordinates
# ══════════════════════════════════════════════════════════════════════════════

def decode_from_coordinates(s1, s2, N, unchecked_coords, p=0.01):
    """
    Given a list of (x,y) coordinates of unchecked stabilizers,
    classify them, build the syndrome, decode with PyMatching, and
    print the recommended Pauli corrections.

    Parameters
    ----------
    s1, s2          : grid dimensions
    N               : number of encoded logical qubits
    unchecked_coords: list of (x, y, stab_type) tuples — stab_type is "V" or "F"
    p               : physical error probability (used for edge weights)

    Returns
    -------
    correction_X : uint8 ndarray, shape (Nq,) — apply X to qubits where value is 1
    correction_Z : uint8 ndarray, shape (Nq,) — apply Z to qubits where value is 1
    """
    (H_V, H_F, logical_X, logical_Z, Nq, defect_vertices, edge_to_id) = build_planar_surface_code(s1, s2, N)

    # Rebuild auxiliary look-up tables for classify_and_build_syndromes
    # (these are cheap to reconstruct and keep the API clean)
    vertex_list = [
        (x, y)
        for x in range(0, s1 + 1)
        for y in range(0, s2 + 1)
        if (x, y) not in defect_vertices
    ]
    face_list = [(x, y) for x in range(s1) for y in range(s2)]
    vid_map = {v: i for i, v in enumerate(vertex_list)}
    fid_map = {f: i for i, f in enumerate(face_list)}

    syndrome_V, syndrome_F = classify_and_build_syndromes(
        unchecked_coords, s1, s2, N, vid_map, fid_map, defect_vertices)

    w = np.log((1 - p) / p)

    # H_V decoder: Z-stabs detect X errors → return physical X-correction
    matcher_V = pymatching.Matching.from_check_matrix(H_V, weights=w)
    # H_F decoder: X-stabs detect Z errors → return physical Z-correction
    matcher_F = pymatching.Matching.from_check_matrix(H_F, weights=w)

    correction_X = matcher_V.decode(syndrome_V)
    correction_Z = matcher_F.decode(syndrome_F)

    print("\n─── Recommended Corrections ───")
    print("Apply X to:")
    for q in np.nonzero(correction_X)[0]:
        print(f"  qubit {q:4d}:  {_qubit_id_to_label(q, s1, s2)}")
    print("Apply Z to:")
    for q in np.nonzero(correction_Z)[0]:
        print(f"  qubit {q:4d}:  {_qubit_id_to_label(q, s1, s2)}")

    return correction_X, correction_Z

def decode_from_given_parity_check_matrix(
    s1, s2, N, unchecked_coords=[], mistake_syndromes=[], p=0.1,
):
    """
    Given a list of (x,y) coordinates of unchecked stabilizers,
    classify them, build the syndrome, decode with PyMatching, and
    print the recommended Pauli corrections.

    Parameters
    ----------
    s1, s2          : grid dimensions
    N               : number of encoded logical qubits
    unchecked_coords: list of (x, y, stab_type) tuples — stab_type is "V" or "F"
    p               : physical error probability used for MWPM edge weights
                      (default 0.1, the prior hardcoded value).

    Returns
    -------
    correction_X : uint8 ndarray, shape (Nq,) — apply X to qubits where value is 1
    correction_Z : uint8 ndarray, shape (Nq,) — apply Z to qubits where value is 1
    """
    (H_V, H_F, logical_X, logical_Z, Nq, defect_vertices, edge_to_id) = build_planar_surface_code(s1, s2, N)

    # Rebuild auxiliary look-up tables for classify_and_build_syndromes
    # (these are cheap to reconstruct and keep the API clean)
    vertex_list = [
        (x, y)
        for x in range(0, s1 + 1)
        for y in range(0, s2 + 1)
        if (x, y) not in defect_vertices
    ]
    face_list = [(x, y) for x in range(s1) for y in range(s2)]
    vid_map = {v: i for i, v in enumerate(vertex_list)}
    fid_map = {f: i for i, f in enumerate(face_list)}

    defect_vertices.update(mistake_syndromes)
    print(defect_vertices)

    syndrome_V, syndrome_F = classify_and_build_syndromes_from_defect_vertices(
        unchecked_coords, s1, s2, N, vid_map, fid_map, defect_vertices)
    p_floor = 1e-6
    p = float(min(max(p, p_floor), 1.0 - p_floor))
    w = np.log((1 - p) / p)

    # H_V decoder: Z-stabs detect X errors → return physical X-correction
    matcher_V = pymatching.Matching.from_check_matrix(H_V, weights=w)
    # H_F decoder: X-stabs detect Z errors → return physical Z-correction
    matcher_F = pymatching.Matching.from_check_matrix(H_F, weights=w)

    correction_X = matcher_V.decode(syndrome_V)
    correction_Z = matcher_F.decode(syndrome_F)
    qubit_flip_X = []
    qubit_flip_Z = []

    print("\n─── Recommended Corrections ───")
    print("Apply X to:")
    for q in np.nonzero(correction_X)[0]:
        qubit_flip_X.append(_qubit_id_to_label(q, s1, s2, return_type="p"))
        print(f"  qubit {q:4d}:  {_qubit_id_to_label(q, s1, s2)}")
    print("Apply Z to:")
    for q in np.nonzero(correction_Z)[0]:
        qubit_flip_Z.append(_qubit_id_to_label(q, s1, s2, return_type="p"))
        print(f"  qubit {q:4d}:  {_qubit_id_to_label(q, s1, s2)}")

    return correction_X, correction_Z, qubit_flip_X, qubit_flip_Z


def decode_MBQC_layerwise_by_parity_check_matrix(mbqc, mistake_syndromes=[]):
    """
    Decode each layer of an MBQC 3D cluster state independently,
    using decode_from_given_parity_check_matrix for error correction.

    Parameters
    ----------
    mbqc : MBQC_3D_cluster_state
        A cluster state object after one or more gates have been applied.
    mistake_syndromes : list of (x, y, z) tuples
        Coordinates of mistake syndromes in 3D. Each entry is grouped
        by its z (layer) coordinate and passed to the per-layer decoder.

    Returns
    -------
    results : dict[int, (correction_X, correction_Z, qubit_flip_X, qubit_flip_Z)]
        Mapping  layer → output of decode_from_given_parity_check_matrix.
    """
    from collections import defaultdict

    s1, s2, N = mbqc.s1, mbqc.s2, mbqc.N
    left_out = mbqc.get_left_out_stabilizers()

    # ── Group unchecked stabilizers by layer (z = t) ─────────────────────────
    layers_unchecked = defaultdict(list)
    for entry in left_out:
        x, y, t, stype = entry[:4]
        layers_unchecked[t].append((x, y, stype))

    # ── Group mistake syndromes by layer (z coordinate) ──────────────────────
    layers_mistakes = defaultdict(list)
    for syndrome in mistake_syndromes:
        x, y, z = syndrome[0], syndrome[1], syndrome[2]
        layers_mistakes[z].append((x, y))

    # ── Collect all layers that need decoding ────────────────────────────────
    all_layers = set(layers_unchecked.keys()) | set(layers_mistakes.keys())

    # ── Decode each layer independently ──────────────────────────────────────
    results = {}
    for t in sorted(all_layers):
        unchecked_coords = layers_unchecked.get(t, [])
        layer_mistakes = layers_mistakes.get(t, [])

        print(f"\n{'─'*20} Layer {t} "
              f"({len(unchecked_coords)} unchecked stabilizers, "
              f"{len(layer_mistakes)} mistake syndromes) {'─'*20}")

        correction_X, correction_Z, qubit_flip_X, qubit_flip_Z = \
            decode_from_given_parity_check_matrix(
                s1, s2, N,
                unchecked_coords=unchecked_coords,
                mistake_syndromes=layer_mistakes,
            )
        results[t] = (correction_X, correction_Z, qubit_flip_X, qubit_flip_Z)

    print(f"\n{'═'*60}")
    print(f"Decoded {len(results)} layer(s): {sorted(results.keys())}")
    print(f"{'═'*60}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Layer-wise decoding for an MBQC 3D cluster state
# ══════════════════════════════════════════════════════════════════════════════

def decode_MBQC_layerwise(mbqc, p=0.01, verbose=True):
    """
    Decode each layer of an MBQC 3D cluster state independently.

    Takes an MBQC_3D_cluster_state object, groups its unchecked stabilizers
    by the layer coordinate *t*, and applies error correction to each layer
    using the same 2D planar surface code.

    Parameters
    ----------
    mbqc    : MBQC_3D_cluster_state
        A cluster state object after one or more gates have been applied.
    p       : float
        Physical error probability (used for PyMatching edge weights).
    verbose : bool
        If True, print a summary for every layer.

    Returns
    -------
    results : dict[int, (ndarray, ndarray)]
        Mapping  layer → (correction_X, correction_Z).
        Each correction array has shape (Nq,) and is uint8.
    """
    s1, s2, N = mbqc.s1, mbqc.s2, mbqc.N
    left_out  = mbqc.get_left_out_stabilizers()

    # ── Group stabilizers by layer t ─────────────────────────────────────────
    from collections import defaultdict
    layers = defaultdict(list)
    for entry in left_out:
        x, y, t, stype = entry[:4]
        layers[t].append((x, y, stype))

    # ── Build surface code & matchers once ───────────────────────────────────
    (H_V, H_F, logical_X, logical_Z,
     Nq, defect_vertices, edge_to_id) = build_planar_surface_code(s1, s2, N)

    vertex_list = [
        (x, y)
        for x in range(0, s1 + 1)
        for y in range(0, s2 + 1)
        if (x, y) not in defect_vertices
    ]
    face_list = [(x, y) for x in range(s1) for y in range(s2)]
    vid_map = {v: i for i, v in enumerate(vertex_list)}
    fid_map = {f: i for i, f in enumerate(face_list)}

    w = np.log((1 - p) / p)
    matcher_V = pymatching.Matching.from_check_matrix(H_V, weights=w)
    matcher_F = pymatching.Matching.from_check_matrix(H_F, weights=w)

    # ── Decode each layer independently ──────────────────────────────────────
    results = {}
    for t in sorted(layers.keys()):
        coords = layers[t]

        # Build syndromes (suppress per-stabilizer printing unless verbose)
        if verbose:
            print(f"\n{'─'*20} Layer {t} ({len(coords)} stabilizers) {'─'*20}")
        syndrome_V, syndrome_F = classify_and_build_syndromes(
            coords, s1, s2, N, vid_map, fid_map, defect_vertices
        ) if verbose else _classify_silent(
            coords, s1, s2, vid_map, fid_map, defect_vertices
        )

        correction_X = matcher_V.decode(syndrome_V)
        correction_Z = matcher_F.decode(syndrome_F)
        results[t] = (correction_X, correction_Z)

        if verbose:
            wx = int(np.sum(correction_X))
            wz = int(np.sum(correction_Z))
            print(f"  → X-correction weight: {wx},  Z-correction weight: {wz}")

    if verbose:
        print(f"\n{'═'*60}")
        print(f"Decoded {len(results)} layer(s): {sorted(results.keys())}")
        print(f"{'═'*60}")

    return results


def _classify_silent(unchecked_coords, s1, s2, vid_map, fid_map, defect_vertices):
    """
    Same logic as classify_and_build_syndromes but without any print output.
    Used internally by decode_MBQC_layerwise when verbose=False.
    """
    nV = len(vid_map)
    nF = len(fid_map)
    syndrome_V = np.zeros(nV, dtype=np.uint8)
    syndrome_F = np.zeros(nF, dtype=np.uint8)

    for entry in unchecked_coords:
        x, y = entry[0], entry[1]
        stype = entry[2] if len(entry) >= 3 else ("V" if x == int(x) and y == int(y) else "F")

        if stype == "V":
            xi, yi = int(x), int(y)
            if (xi, yi) in vid_map:
                syndrome_V[vid_map[(xi, yi)]] = 1
        elif stype == "F":
            fx, fy = int(x - 0.5), int(y - 0.5)
            if (fx, fy) in fid_map:
                syndrome_F[fid_map[(fx, fy)]] = 1

    return syndrome_V, syndrome_F


# ══════════════════════════════════════════════════════════════════════════════
# Monte Carlo logical error rate estimation (sequential)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_logical_error_rate(s1, s2, N, p, num_shots,
                                noise_model="depolarizing"):
    """
    Estimate per-qubit and overall logical error rates via Monte Carlo sampling.

    Convention
    ----------
    H_V (Z-stabs) detects X errors  →  faults_matrix = logical_Z
    H_F (X-stabs) detects Z errors  →  faults_matrix = logical_X

    A logical Z error on qubit i is counted when the decoder's predicted logical
    Z̄_i flip disagrees with the actual logical Z̄_i flip caused by the noise.
    Likewise for logical X errors.

    Parameters
    ----------
    s1, s2      : grid dimensions
    N           : number of encoded logical qubits
    p           : physical error probability per qubit per round
    num_shots   : number of Monte Carlo trials
    noise_model : "depolarizing" or "independent"

    Returns
    -------
    per_qubit_Z_rates : float ndarray, shape (N,)
    per_qubit_X_rates : float ndarray, shape (N,)
    overall_Z_rate    : float  (fraction of shots with ANY logical Z error)
    overall_X_rate    : float  (fraction of shots with ANY logical X error)
    """
    (H_V, H_F, logical_X, logical_Z,
     Nq, defect_vertices, _) = build_planar_surface_code(s1, s2, N)

    # Effective marginal error rate for edge weight computation
    p_eff = (2 * p / 3) if noise_model == "depolarizing" else p
    w = np.log((1 - p_eff) / p_eff)

    # Build matchers with logical operators embedded as faults_matrix.
    # decode() then directly returns shape-(N,) predicted logical-flip vectors.
    matcher_V = pymatching.Matching.from_check_matrix(
        H_V, weights=w, faults_matrix=logical_Z)   # predicts Z̄ flips
    matcher_F = pymatching.Matching.from_check_matrix(
        H_F, weights=w, faults_matrix=logical_X)   # predicts X̄ flips

    per_qubit_Z_errors = np.zeros(N, dtype=int)
    per_qubit_X_errors = np.zeros(N, dtype=int)
    overall_Z_errors   = 0
    overall_X_errors   = 0

    for _ in range(num_shots):
        noise_X, noise_Z = sample_noise(Nq, p, noise_model)

        # Syndromes
        syndrome_V = H_V.dot(noise_X) % 2   # Z-stabs fire on X errors
        syndrome_F = H_F.dot(noise_Z) % 2   # X-stabs fire on Z errors

        # Decode → predicted logical flips, shape (N,)
        pred_Z_flip = matcher_V.decode(syndrome_V)
        pred_X_flip = matcher_F.decode(syndrome_F)

        # Actual logical flips caused by the sampled noise
        actual_Z_flip = (logical_Z @ noise_X) % 2   # shape (N,)
        actual_X_flip = (logical_X @ noise_Z) % 2   # shape (N,)

        # Per-qubit error tracking
        Z_mismatch = (pred_Z_flip != actual_Z_flip)  # bool array, shape (N,)
        X_mismatch = (pred_X_flip != actual_X_flip)

        per_qubit_Z_errors += Z_mismatch.astype(int)
        per_qubit_X_errors += X_mismatch.astype(int)

        if np.any(Z_mismatch):
            overall_Z_errors += 1
        if np.any(X_mismatch):
            overall_X_errors += 1

    per_qubit_Z_rates = per_qubit_Z_errors / num_shots
    per_qubit_X_rates = per_qubit_X_errors / num_shots
    overall_Z_rate    = overall_Z_errors   / num_shots
    overall_X_rate    = overall_X_errors   / num_shots

    return per_qubit_Z_rates, per_qubit_X_rates, overall_Z_rate, overall_X_rate


# ══════════════════════════════════════════════════════════════════════════════
# Monte Carlo logical error rate estimation (vectorised / fast)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_logical_error_rate_fast(s1, s2, N, p, num_shots,
                                     noise_model="depolarizing"):
    """
    Vectorised version of estimate_logical_error_rate using decode_batch.
    The inner loop runs in C++ rather than Python, giving significant speedups
    for large num_shots or small codes.

    Returns
    -------
    Same as estimate_logical_error_rate:
    per_qubit_Z_rates, per_qubit_X_rates, overall_Z_rate, overall_X_rate
    """
    (H_V, H_F, logical_X, logical_Z,
     Nq, defect_vertices, _) = build_planar_surface_code(s1, s2, N)

    p_eff = (2 * p / 3) if noise_model == "depolarizing" else p
    w = np.log((1 - p_eff) / p_eff)

    matcher_V = pymatching.Matching.from_check_matrix(
        H_V, weights=w, faults_matrix=logical_Z)
    matcher_F = pymatching.Matching.from_check_matrix(
        H_F, weights=w, faults_matrix=logical_X)

    # ── Sample all shots at once ─────────────────────────────────────────────
    if noise_model == "depolarizing":
        r = np.random.random((num_shots, Nq))
        noise_X = ((r < p / 3) | ((r >= 2*p/3) & (r < p))).astype(np.uint8)
        noise_Z = (((r >= p/3) & (r < 2*p/3)) | ((r >= 2*p/3) & (r < p))).astype(np.uint8)
    else:   # independent
        noise_X = (np.random.random((num_shots, Nq)) < p).astype(np.uint8)
        noise_Z = (np.random.random((num_shots, Nq)) < p).astype(np.uint8)

    # Syndromes: shape (num_shots, nV) and (num_shots, nF)
    syndromes_V = (noise_X @ H_V.T.toarray()) % 2
    syndromes_F = (noise_Z @ H_F.T.toarray()) % 2

    # Batch decode: shape (num_shots, N)
    pred_Z = matcher_V.decode_batch(syndromes_V)
    pred_X = matcher_F.decode_batch(syndromes_F)

    # Actual logical flips: shape (num_shots, N)
    actual_Z = (noise_X @ logical_Z.T) % 2
    actual_X = (noise_Z @ logical_X.T) % 2

    # ── Error statistics ─────────────────────────────────────────────────────
    Z_mismatch = (pred_Z != actual_Z)    # shape (num_shots, N)
    X_mismatch = (pred_X != actual_X)

    per_qubit_Z_rates = Z_mismatch.mean(axis=0)   # shape (N,)
    per_qubit_X_rates = X_mismatch.mean(axis=0)
    overall_Z_rate    = float(np.any(Z_mismatch, axis=1).mean())
    overall_X_rate    = float(np.any(X_mismatch, axis=1).mean())

    return per_qubit_Z_rates, per_qubit_X_rates, overall_Z_rate, overall_X_rate


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # ── A) Decode from syndrome coordinates ─────────────────────────────────
    s1, s2, N = 20, 20, 5

    MBQC = MBQC_3D_cluster_state(s1, s2, N)
    MBQC.CNOT(4,0)  
    points = MBQC.get_left_out_stabilizers()
    defects = []
    for point in points:
        if point[2] == 0:
            defects.append((point[0], point[1], point[3]))
    print("=" * 60)
    print(f"Decoding example: s1={s1}, s2={s2}, N={N}")
    print("=" * 60)
    decode_from_coordinates(s1, s2, N, defects, p=0.05)

    # ── B) Threshold sweep ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Threshold simulation")
    print("=" * 60)

    num_shots   = 3000
    error_rates = np.linspace(0.001, 0.01, 1)
    configs     = [(20, 20, 5), (20, 20, 4), (20, 20, 3)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for (s1, s2, N) in configs:
        overall_Z, overall_X = [], []
        for p in error_rates:
            _, _, oz, ox = estimate_logical_error_rate_fast(
                s1, s2, N, p, num_shots, noise_model="depolarizing")
            overall_Z.append(oz)
            overall_X.append(ox)
            print(f"  s1={s1}, s2={s2}, N={N}, p={p:.3f} "
                  f"→ overall Z-rate={oz:.4f}, X-rate={ox:.4f}")
        lbl = f"s1={s1},s2={s2},N={N}"
        axes[0].plot(error_rates, overall_Z, "o-", label=lbl)
        axes[1].plot(error_rates, overall_X, "o-", label=lbl)

    for ax, title in zip(axes, ["Overall logical Z error rate",
                                 "Overall logical X error rate"]):
        ax.set_xlabel("Physical error rate p")
        ax.set_ylabel("Logical error rate")
        #ax.set_yscale("log")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, which="both", ls="--", alpha=0.4)

    plt.tight_layout()
    #plt.savefig("threshold.png", dpi=150)
    plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# 3D RHG Lattice Pymatching Decoder
# ══════════════════════════════════════════════════════════════════════════════

def build_3d_rhg_lattice(s1: int, s2: int, s3: int):
    """
    Build parity check matrices for an MBQC 3D RHG lattice.
    
    Parameters
    ----------
    s1, s2, s3 : dimensions of the 3D lattice
    
    Returns
    -------
    H_V : csc_matrix
        Parity check matrix for Z errors (checked by dual cubes).
    H_F : csc_matrix
        Parity check matrix for X errors (checked by primal cubes).
    Nq : int
        Total number of nodes (qubits) in the 3D graph.
    tracker : PauliFrameTracker
        The initialized tracker object with cube definitions.
    G : nx.Graph
        The 3D RHG cluster state graph.
    """
    from .build_3d_circuit import generate_RHG_graph
    from .pauli_frame import PauliFrameTracker
    from scipy.sparse import csc_matrix
    
    G = generate_RHG_graph(s1, s2, s3, N=0)
    # The total number of node indices should be based on the maximum node ID, 
    # not the count of nodes, because some may have been removed or skipped.
    Nq_total = max(G.nodes()) + 1 if G.nodes() else 0
    tracker = PauliFrameTracker(G, s1, s2, s3)
    
    primal_cubes = list(tracker.primal_cubes.keys())
    dual_cubes = list(tracker.dual_cubes.keys())
    
    # H_F corresponds to primal cubes, detecting X-errors on dual qubits
    H_F = np.zeros((len(primal_cubes), Nq_total), dtype=np.uint8)
    for row, centre in enumerate(primal_cubes):
        qubits = tracker.primal_cubes[centre]
        for q in qubits:
            H_F[row, q] = 1
            
    # H_V corresponds to dual cubes, detecting Z-errors on primal qubits
    H_V = np.zeros((len(dual_cubes), Nq_total), dtype=np.uint8)
    for row, centre in enumerate(dual_cubes):
        qubits = tracker.dual_cubes[centre]
        for q in qubits:
            H_V[row, q] = 1
            
    return csc_matrix(H_V), csc_matrix(H_F), Nq_total, tracker, G


def decode_from_3d_syndromes(s1: int, s2: int, s3: int, 
                             primal_syndromes: dict = None, 
                             dual_syndromes: dict = None, 
                             p: float = 0.01):
    """
    Decode 3D error syndromes using PyMatching.
    
    Parameters
    ----------
    s1, s2, s3 : dimensions
    primal_syndromes : dict 
        Mapping (x,y,z) centre -> parity (0 or 1). Nonzero = X-error detected.
    dual_syndromes : dict 
        Mapping (x,y,z) centre -> parity (0 or 1). Nonzero = Z-error detected.
    p : physical error probability used for decoder edge weights
    
    Returns
    -------
    correction_X : array of X corrections (applied to dual qubits)
    correction_Z : array of Z corrections (applied to primal qubits)
    """
    import pymatching
    
    if primal_syndromes is None:
        primal_syndromes = {}
    if dual_syndromes is None:
        dual_syndromes = {}
        
    H_V, H_F, Nq, tracker, G = build_3d_rhg_lattice(s1, s2, s3)
    
    # Convert dicts to binary syndrome vectors
    primal_cubes = list(tracker.primal_cubes.keys())
    dual_cubes = list(tracker.dual_cubes.keys())
    
    syndrome_F = np.zeros(len(primal_cubes), dtype=np.uint8)
    for i, centre in enumerate(primal_cubes):
        syndrome_F[i] = primal_syndromes.get(centre, 0)
        
    syndrome_V = np.zeros(len(dual_cubes), dtype=np.uint8)
    for i, centre in enumerate(dual_cubes):
        syndrome_V[i] = dual_syndromes.get(centre, 0)
        
    # w = ln((1-p)/p)
    w = np.log((1 - p) / p)
    
    matcher_F = pymatching.Matching.from_check_matrix(H_F, weights=w)
    matcher_V = pymatching.Matching.from_check_matrix(H_V, weights=w)
    
    correction_X = matcher_F.decode(syndrome_F)
    correction_Z = matcher_V.decode(syndrome_V)
    
    print("\n─── PyMatching 3D RHG Corrections ───")
    x_qubits = np.nonzero(correction_X)[0]
    z_qubits = np.nonzero(correction_Z)[0]
    
    if len(x_qubits) > 0:
        print(f"Apply X to {len(x_qubits)} dual qubits:")
        for q in x_qubits:
            print(f"  qubit {q:4d} at pos: {G.nodes[q].get('pos')}")
    else:
        print("No X corrections needed.")
        
    if len(z_qubits) > 0:
        print(f"Apply Z to {len(z_qubits)} primal qubits:")
        for q in z_qubits:
            print(f"  qubit {q:4d} at pos: {G.nodes[q].get('pos')}")
    else:
        print("No Z corrections needed.")
        
    return correction_X, correction_Z


def demo_3d_decode():
    """
    Demonstrate mapping measurement errors to 3D PyMatching decoding.
    """
    s1, s2, s3 = 3, 3, 3
    print(f"Starting 3D demo with lattice size {s1}x{s2}x{s3}...")
    
    H_V, H_F, Nq, tracker, G = build_3d_rhg_lattice(s1, s2, s3)
    
    # Artificially inject errors deep in the bulk (e.g., z=1.5, x=1.5, y=1.5)
    dual_qubits = [n for n, d in G.nodes(data=True) if d.get('kind') == 'dual' and d['pos'][2] == 1.5]
    primal_qubits = [n for n, d in G.nodes(data=True) if d.get('kind') == 'primal' and d['pos'][2] == 1.5 and 1 <= d['pos'][0] <= 2 and 1 <= d['pos'][1] <= 2]
    
    if dual_qubits:
        err_q1 = dual_qubits[len(dual_qubits)//2]
    else:
        err_q1 = [n for n, d in G.nodes(data=True) if d.get('kind') == 'dual'][0]
        
    if primal_qubits:
        err_q2 = primal_qubits[0]
    else:
        err_q2 = [n for n, d in G.nodes(data=True) if d.get('kind') == 'primal'][0]
    
    print(f"\nInjecting individual errors:")
    print(f"  X error on dual qubit {err_q1} at pos {G.nodes[err_q1].get('pos')}")
    print(f"  Z error on primal qubit {err_q2} at pos {G.nodes[err_q2].get('pos')}")
    
    error_vector = np.zeros(Nq, dtype=np.uint8)
    error_vector[err_q1] = 1 # Dual qubit -> will trigger H_F (primal cubes)
    
    error_vector_Z = np.zeros(Nq, dtype=np.uint8)
    error_vector_Z[err_q2] = 1 # Primal qubit -> will trigger H_V (dual cubes)
    
    # Compute syndrome via matrix multiplication mod 2
    # Primal cubes check dual qubits
    syn_f_vec = (H_F @ error_vector) % 2
    # Dual cubes check primal qubits
    syn_v_vec = (H_V @ error_vector_Z) % 2
    
    # Map back to dict format based on Tracker's cube ordering
    primal_cubes = list(tracker.primal_cubes.keys())
    dual_cubes = list(tracker.dual_cubes.keys())
    
    primal_syndromes = {primal_cubes[i]: syn_f_vec[i] for i in range(len(primal_cubes))}
    dual_syndromes = {dual_cubes[i]: syn_v_vec[i] for i in range(len(dual_cubes))}
    
    print(f"\nDetected {np.sum(syn_f_vec)} X-error faults (primal cubes).")
    print(f"Detected {np.sum(syn_v_vec)} Z-error faults (dual cubes).")
    
    correction_X, correction_Z = decode_from_3d_syndromes(s1, s2, s3, primal_syndromes, dual_syndromes, p=0.01)
    
    # Verify corrections
    print(f"\nCorrection for X successful? {bool(correction_X[err_q1] == 1 and np.sum(correction_X) == 1)}")
    print(f"Correction for Z successful? {bool(correction_Z[err_q2] == 1 and np.sum(correction_Z) == 1)}")
