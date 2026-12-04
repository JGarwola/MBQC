"""Audit script. Checks that code distance, defect placement, chain length
and per-qubit error rates scale with d as expected.

For each d ∈ {6, 9, 12, 15, 18}:
  * Defect anchor positions
  * |Z̄| (chain edges) from _MBQC_Logical_Pauli_on_qubit
  * |X̄| (star edges) from _coboundary_line_given_point
  * Graph node count
  * Number of measurements per layer
  * Per-qubit bit-flip rate p_q at sig_0 = 0.075 (a noise level near threshold)
"""

# --- repo path setup -----------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "visualization"),
           _os.path.join(REPO_ROOT, "sweeps"),
           _os.path.join(REPO_ROOT, "diagnostics"),
           _os.path.join(REPO_ROOT, "verification"),
           REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import os, sys, types
import numpy as np

fake = types.ModuleType("quimb"); fake.measure = lambda *a, **kw: None
sys.modules.setdefault("quimb", fake)

from utils.MBQC_model_with_decoding import (
    _MBQC_arangement_of_qubits,
    _MBQC_Logical_Pauli_on_qubit,
    _coboundary_line_given_point,
    MBQC_3D_cluster_state,
)
from utils.build_3d_circuit import generate_RHG_graph_with_MBQC_circuit
from utils.noise_model import measurement_error_rates

SIG_0 = 0.075

print(f"{'d':>3} {'s2//3':>6} {'def1':>8} {'def2':>8} {'|Z̄|':>4} {'|X̄|':>4} "
      f"{'#nodes':>8} {'p_q(min)':>10} {'p_q(max)':>10} {'p_q(median)':>13}")
print("-" * 88)

for d in (6, 9, 12, 15, 18):
    s1 = s2 = d
    N = 1

    # 1. Defect anchor positions
    coords = _MBQC_arangement_of_qubits(s1, s2, N)
    anchors = [tuple(c[1]) for c in coords]
    def1, def2 = anchors[0], anchors[1]

    # 2. |X̄| = star size (coboundary of first anchor)
    x_edges = _coboundary_line_given_point(def1)
    x_size = len(x_edges)

    # 3. |Z̄| = chain length between anchors
    z_edges = _MBQC_Logical_Pauli_on_qubit(0, coords, gate="Z")
    z_size = len(z_edges)

    # 4. Build a small lattice (3-layer Id memory) and check graph size + per-qubit p
    m = MBQC_3D_cluster_state(s1=s1, s2=s2, N=N)
    m.Id(0); m.Id(0); m.Id(0)
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, N, m)
    n_nodes = G.number_of_nodes()

    # 5. Per-qubit GKP bit-flip probability at sig_0 = 0.075
    # X-basis readout of every mode (the bulk measurement of an Id memory)
    p_qs = list(measurement_error_rates(G, SIG_0, [(q, "X") for q in G.nodes]).values())
    p_min = min(p_qs); p_max = max(p_qs); p_med = float(np.median(p_qs))

    print(f"{d:>3} {s2//3:>6} {str(def1):>8} {str(def2):>8} {z_size:>4} {x_size:>4} "
          f"{n_nodes:>8} {p_min:>10.6f} {p_max:>10.6f} {p_med:>13.6f}")

print()
print("Notes:")
print(f"  • |Z̄| (chain) should grow with d as s2//3 — this is the dist. that protects X→X.")
print(f"  • |X̄| (star) should be 4 always — fixed.")
print(f"  • At sig_0 = {SIG_0}, p_q values should be small (< ~5%) and roughly d-independent.")
print(f"  • If p_q DOES depend on d (because GKP covariance integrates over lattice),")
print(f"    that affects the per-shot error rate independently of code distance.")
