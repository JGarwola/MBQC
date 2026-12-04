"""COMPATIBILITY FACADE (2026-07 modularization).

The original 2400-line module was split into focused submodules:

    utils/gf2.py             - GF(2) solvers (solve_gf2, coset min-weight)
    utils/rhg_graph.py       - RHG lattice/graph construction
    utils/circuit_builder.py - measurement pattern + Qiskit circuit
    utils/pipeline.py        - run_error_corrected (the QEC pipeline driver)

Every public (and historically-imported private) name is re-exported here, so
`from utils.build_3d_circuit import run_error_corrected` keeps working. New
code should import from the specific submodule. Line-number references to this
file in older docs/notes predate the split - grep the submodules instead.
"""

from .gf2 import (  # noqa: F401
    solve_gf2,
    solve_gf2_coset_min_weight,
)
from .rhg_graph import (  # noqa: F401
    link_midpoint,
    in_window,
    generate_surface_code,
    generate_RHG_graph,
    generate_RHG_graph_with_MBQC_circuit,
)
from .circuit_builder import (  # noqa: F401
    ybar_support_bases,
    _encoding_at_z,
    build_circuit_3d_gate_based_byproducts,
    build_circuit_3d_with_frame_tracking,
    get_measurement_pattern_from_MBQC_model,
)
from .pipeline import (  # noqa: F401
    run_error_corrected,
)
