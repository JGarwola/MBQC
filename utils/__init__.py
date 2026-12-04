"""Core MBQC/RHG library package.

Architecture (see utils/README.md for the full guide):

    cell_complex     cubic-lattice cell complexes (0/1/2/3-cells)
    rhg_graph        RHG cluster-state graph construction
    gate_geometry    defect-tube emitters for each logical gate
    cluster_model    MBQC_3D_cluster_state - the gate model (Id/X/Z/CNOT/H/S/...)
    dislocation_lattice  dislocation & hcut lattices (Hadamard_dislocation, mixed CNOT)
    circuit_builder  measurement pattern + Qiskit circuit (frame-tracked)
    noise_model      Aer noise models + GKP/CV covariance (total_Sigma)
    pipeline         run_error_corrected - the end-to-end QEC driver
    gf2              GF(2) solvers for correlation surfaces
    pauli_frame      classical Pauli-frame tracking
    planar_decoder   layer-wise 2D + direct 3D decoding stack
    plotting3d       lattice visualization helpers
    fixed_cnot       FixedCNOTModel (alternate model; CNOT_via_ancilla)

`build_3d_circuit` and `MBQC_model_with_decoding` are compatibility facades
re-exporting the split modules; all historical imports keep working.

Quickstart:

    from utils import MBQC_3D_cluster_state, run_error_corrected
    m = MBQC_3D_cluster_state(6, 6, 1)   # d=6 lattice, one logical qubit
    m.Id(0); m.Id(0); m.Id(0)            # three memory layers
    shots = run_error_corrected(s1=6, s2=6, N=m.N, MBQC_model=m,
                                noise_variance=0.0, noise_type='physical',
                                shots=20, input_logical_basis='X',
                                output_logical_basis='X')
    fidelity = sum(1 for s in shots if s['logical_outcomes'][0]['error'] == 0) / len(shots)
"""

# Lazy public API (PEP 562): `from utils import MBQC_3D_cluster_state` works
# without paying the qiskit/pymatching import cost for `import utils` alone.
_PUBLIC = {
    "MBQC_3D_cluster_state": ("cluster_model", "MBQC_3D_cluster_state"),
    "run_error_corrected": ("pipeline", "run_error_corrected"),
    "generate_RHG_graph": ("rhg_graph", "generate_RHG_graph"),
    "FixedCNOTModel": ("fixed_cnot", "FixedCNOTModel"),
}

def __getattr__(name):
    if name in _PUBLIC:
        import importlib
        mod, attr = _PUBLIC[name]
        return getattr(importlib.import_module(f".{mod}", __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = list(_PUBLIC)
