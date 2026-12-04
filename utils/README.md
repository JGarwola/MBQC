# utils/ — the core MBQC library

Everything needed to define a logical computation on the 3D RHG cluster
state and measure its fidelity under noise. This guide is written for
someone new to the codebase; the physics conventions come first because
every module leans on them.

## The model in one paragraph

We simulate **measurement-based quantum computation** on the
Raussendorf–Harrington–Goyal (RHG) 3D cluster state. Logical qubits are
**pairs of defect tubes** ("holes" where stabilizers go unchecked) running
along the z-axis (z = simulated time; one logical gate = one or more
z-layers). Logical gates are **geometry**: braiding, opening/closing, or
dislocating the tubes. The defect-tube qubits are removed from the graph
before the CZ gates are applied, so they are never entangled or measured.
Without noise this is the same as measuring them in Z, and it also removes
their CZ and readout noise. Every other physical qubit is measured (bulk in
X, input/output layers in the chosen logical basis); measurement
randomness is handled classically by **Pauli-frame tracking** (no
conditional gates in the circuit), and physical errors are corrected by
**minimum-weight matching** (PyMatching) on the cube-stabilizer syndromes.

Geometry conventions (used *everywhere*):

- Primal vertices at integer `(x, y, z)`; primal qubits on midpoints of
  primal links. Dual everything is shifted by `(0.5, 0.5, 0.5)`.
- Primal cubes (half-integer centres): 6 dual-qubit faces → X-error
  syndrome. Dual cubes (integer centres): 6 primal-qubit faces → Z-error
  syndrome.
- A logical qubit `i` is encoded `"V"` (primal/vertex) or `"F"` (dual/face);
  N qubits are laid out along x by `gate_geometry._MBQC_arangement_of_qubits`.
- `|Z̄| = s2//3` sets the effective code distance of the Z-logical;
  `s2 >= 5` is asserted (the two defects of a qubit collapse below that).

## Data flow

```
                 (you write this part)
  cluster_model.MBQC_3D_cluster_state(s1, s2, N)
      .Id(q) .X(q) .Z(q)
      .CNOT_ft(c, t, ...)                          ← braided CNOT
      .Hadamard_dislocation_bothstrands(q, closure="arch", ...)  ← Hadamard
      .S_rebit_dual(j, ir, closure="arch", ...)    ← rebit phase gate
      .inject_state(q, basis)                      ← state injection
      (the fault-tolerant settings of the three gates are built by
       diagnostics/ft/{cnot_ft,h_clearance,s_clearance}.ft_model(d))
        │  each gate appends defect-tube layers ("left-out stabilizers")
        │  via gate_geometry.* emitters, and advances model.layer
        ▼
  pipeline.run_error_corrected(s1, s2, N, MBQC_model=m, noise_variance, noise_type,
                               shots, input_logical_basis, output_logical_basis)
        │
        ├─ 1. rhg_graph.generate_RHG_graph_with_MBQC_circuit  → networkx graph G
        │       (defect tubes removed / dislocations built; uses
        │        dislocation_lattice for Hadamard_dislocation & mixed CNOT)
        ├─ 2. circuit_builder.get_measurement_pattern_from_MBQC_model
        │       (X bulk, Z on defect sites left in G, logical bases on I/O planes)
        ├─ 3. circuit_builder.build_circuit_3d_with_frame_tracking → Qiskit circuit
        ├─ 4. noise_model  (measurement / depolarizing / physical GKP:
        │       per-qubit error rates from the CV covariance)
        ├─ 5. sampling: Stim with classical measurement flips (default for
        │       physical and measurement noise), else AerSimulator('stabilizer')
        └─ 6. per shot: pauli_frame propagation → checks.cube_checks syndromes →
               PyMatching MWPM decode (+ gf2 correlation-surface solve) →
               fold corrections → logical_outcomes[q] =
               {error, out_parity, bulk_parity, input_parity}

  fidelity = fraction of shots with error == 0 on all relevant qubits
```

## Module map

| Module | Role |
| --- | --- |
| `cell_complex.py` | 0/1/2/3-cells of the cubic lattice (foundation) |
| `rhg_graph.py` | RHG graph construction (plain + gate-model-driven) |
| `gate_geometry.py` | per-gate defect-tube emitters (braids, Hadamard constructions, logical-Pauli supports) |
| `cluster_model.py` | `MBQC_3D_cluster_state` — the gate model class |
| `dislocation_lattice.py` | dislocation / hcut lattice builders (dislocation-H, mixed-sublattice CNOT) |
| `circuit_builder.py` | measurement pattern + frame-tracked Qiskit circuit |
| `noise_model.py` | GKP noise model v2 (default: per-edge noisy CZ, closed-form per-mode covariance `mode_covariances`, `measurement_error_rates`, `gkp_quadrature`), the legacy v1 model (`MBQC_NOISE_MODEL=v1`) and the Aer noise models |
| `checks.py` | syndrome checks of the measured cluster (cubes whose parity the stabilizers fix, including at boundaries and defect walls) |
| `pipeline.py` | `run_error_corrected` — the end-to-end driver |
| `gf2.py` | GF(2) solvers (correlation surfaces, guarded coset min-weight) |
| `pauli_frame.py` | `PauliFrameTracker` + frame-tracked runners |
| `planar_decoder.py` | layer-wise 2D planar + direct 3D decoders (notebook-era stack) |
| `plotting3d.py` | 3D lattice plots (sets project rcParams on import) |
| `fixed_cnot.py` | `FixedCNOTModel` (alternate model; `CNOT_via_ancilla`) + `rhg_mbqc.py`, its stim harness |
| `build_3d_circuit.py`, `MBQC_model_with_decoding.py` | **compatibility facades** re-exporting the split modules (kept so older imports still work) |

## Using it

```python
from utils import MBQC_3D_cluster_state, run_error_corrected

m = MBQC_3D_cluster_state(6, 6, 1)          # d=6, one logical qubit
for _ in range(10):
    m.Id(0)                                  # ten memory layers
shots = run_error_corrected(
    s1=6, s2=6, N=m.N, MBQC_model=m,
    noise_variance=0.06, noise_type='physical',   # GKP sigma_0 = 0.06
    shots=50, input_logical_basis='X', output_logical_basis='X')
ok = sum(all(r['logical_outcomes'][q]['error'] == 0 for q in range(m.N))
         for r in shots)
print('fidelity =', ok / len(shots))
```

For the benchmarked gates, build the model with the `ft_model(d)` function
of `diagnostics/ft/cnot_ft.py`, `h_clearance.py` or `s_clearance.py`, as the
workers in `sweeps/` do (`cnot_ft_worker.py`, `hft_worker.py`,
`sft_worker.py`). They also show which input and output bases each gate is
read in. Read every gate in two conjugate bases: a measure-and-reprepare
channel passes a single-basis test.

The model class still has older gate methods (`CNOT`, `CNOT_compact`,
`CNOT_compact_legacy`, `Hadamard`, `Hadamard_full`, the half-cell and
midline Hadamards, `S_rebit`). They are kept for the regressions and are
not the gates of the paper. The all-primal braids and the worldline
Hadamards are measure-and-reprepare channels, not coherent gates.

## Before you trust a change

Run `verification/_dbg_io_matrix.py` after touching `pipeline.py`,
`circuit_builder.py`, `rhg_graph.py`, `checks.py` or `gf2.py`. It is a p = 0
determinism matrix and takes about 2 minutes. The correct output is 8 PASS
and 2 FAIL, where the two failures are deliberate honesty controls. After
touching `gate_geometry.py` or `cluster_model.py`, run the clearance checks
in `diagnostics/ft/` and the Stim regressions in `verification/` (see
[verification/README.md](../verification/README.md)).
