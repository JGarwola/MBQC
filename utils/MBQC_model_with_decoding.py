"""COMPATIBILITY FACADE (2026-07 modularization).

The original 3400-line module was split into focused submodules:

    utils/plotting3d.py     - 3D lattice visualization helpers (+ rcParams)
    utils/gate_geometry.py  - defect-tube emitters for each logical gate
    utils/cluster_model.py  - the MBQC_3D_cluster_state gate model class
    utils/planar_decoder.py - 2D planar / 3D direct decoding stack

Every public (and historically-imported private) name is re-exported here, so
`from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state` keeps
working. New code should import from the specific submodule. Line-number
references to this file in older docs/notes predate the split.
"""

from .plotting3d import (  # noqa: F401
    fsize,
    tsize,
    tdir,
    major,
    minor,
    style,
    link_midpoint,
    in_window,
    draw_cube_edges_infinite,
    primal_dual_G1_nearest_graph,
    plot_3d_graph_infinite_cutout,
    _get_dual_node_coordinates,
    _get_dual_node_coordinates_with_links,
)
from .gate_geometry import (  # noqa: F401
    _MBQC_arangement_of_qubits,
    _boundary_plane_given_face_center,
    _coboundary_line_given_point,
    _MBQC_Logical_Pauli_on_qubit,
    _open_1_CNOT_face_qubit_by_not_checking_face_stabilizers,
    _move_CNOT_face_qubit_to_bottom,
    _close_1_vertex_logical_qubit_by_vertex_stabilizer,
    _close_1_vertex_logical_qubit_by_vertex_stabilizer_sl,
    _move_CNOT_face_qubit_around_target_qubit,
    _open_1_vertex_logical_qubit_by_vertex_stabilizer,
    _open_1_vertex_logical_qubit_by_vertex_stabilizer_sl,
    _move_CNOT_face_qubit_up,
    _close_1_CNOT_face_qubit_by_not_checking_face_stabilizers,
    _Extend_unmeasured_stabilizers,
    _test_close_then_open_vertex_stabilizer_with_dual_cycle,
    _test_close_then_open_vertex_stabilizer,
    test_dual_wraps_around_the_target_qubit,
    _MBQC_Logical_CNOT,
    _MBQC_Logical_CNOT_compact,
    _move_CNOT_face_qubit_around_target_qubit_compact,
    _move_CNOT_face_qubit_to_bottom_sl,
    _move_CNOT_face_qubit_up_sl,
    _close_1_CNOT_face_qubit_sl,
    _move_CNOT_face_qubit_around_target_qubit_v10,
    _MBQC_Logical_CNOT_compact_v10,
    _MBQC_Logical_CNOT_compact_legacy,
    _shift_half_lattice_around_target_qubit,
    _close_1_Hadamard_face_qubit_by_not_checking_face_stabilizers,
    _open_1_Hadamard_logical_qubit_by_not_checking_vertex_stabilizers,
    _MBQC_Logical_Hadamard,
    get_qubit_coordinates,
)
from .cluster_model import (  # noqa: F401
    MBQC_3D_cluster_state,
)
from .planar_decoder import (  # noqa: F401
    build_planar_surface_code,
    _qubit_id_to_label,
    classify_and_build_syndromes,
    classify_and_build_syndromes_from_defect_vertices,
    sample_noise,
    decode_from_coordinates,
    decode_from_given_parity_check_matrix,
    decode_MBQC_layerwise_by_parity_check_matrix,
    decode_MBQC_layerwise,
    _classify_silent,
    estimate_logical_error_rate,
    estimate_logical_error_rate_fast,
    build_3d_rhg_lattice,
    decode_from_3d_syndromes,
    demo_3d_decode,
)
