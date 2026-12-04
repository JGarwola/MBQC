"""Mixed-sublattice braided CNOT through the decoding pipeline.

This is the both-sector coherent CNOT of arXiv:2412.09781v3 Fig-4. The
control is F-encoded (dual open worldline) and the target is V-encoded
(primal hole). The control's lower worldline winds the target hole once.
The all-V braid is X-sector only, because its closed dual ring measures
the enclosed Z̄ flux. This braid is coherent in BOTH sectors, because a
primal correlation surface can terminate on the V target and a dual
surface on the F control (the type-locked-surface rule, RHG /
Fowler-Goyal 0805.3202).

The geometry is a rigid Δx=-1 translation of the stim-verified
rebit_s_mixed_braid.py CNOT onto the pipeline's
_MBQC_arangement_of_qubits(9,6,2) standard positions (target q0 holes
(2,2),(2,4); control q1 dual holes (5.5,1.5),(5.5,3.5)). The braid moves
q1's lower hole (5.5,1.5)->(5.5,2.5), so q1's readout is overridden to
the moved output pair (build_3d_circuit `_mc_supports`, analogous to the
dislocation-H `_dl_supports`).

Pipeline hooks (both gated on `_mixed_cnot`, no-op for every other model):
  * generate_RHG_graph_with_MBQC_circuit: builds via build_dislocation_lattice
    (y_d=None = plain lattice + tube puncture) so the exact verified geometry
    is reused.
  * run_error_corrected `_mc_supports`: moved-hole readout override for q1.

What the script shows:
  X-sector: decodes end-to-end at p=0 with 0 errors. X̄_1 -> X̄_0 X̄_1
            (surface footprint surf[q1]->{0,1}, surf[q0]->{0}).
  Z-sector: the dual membranes build, close and anchor to the correct
            outputs (surf[q0] z=5.5 -> q0, surf[q1] z=5.5 -> q1). The
            target surface surf[q0] spreads to both inputs, Z̄_0 -> Z̄_0 Z̄_1,
            which is the CNOT Z-coupling the all-V braid destroys. The
            x-split footprint used here is too crude for wide dual
            membranes, so it can misread surf[q1]. A clean Z truth table
            needs a proper Heisenberg image extraction. Making the
            F-control's Z-surface min-weight and input-anchored under noise
            also needs the V-gated coset retry and star_cols in
            build_3d_circuit.py to be dualized.

Run:  python3 verification/mixed_cnot_pipeline.py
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

import sys, os, types
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import numpy as np
from utils.build_3d_circuit import run_error_corrected

# ── Geometry (standard _MBQC_arangement_of_qubits(9,6,2) positions) ──────────
Q0 = [(2, 2), (2, 4)]          # V target holes (straight, full height)
Q1_B = [(5.5, 3.5)]            # F control upper hole (straight)
Q1_A_BRAID = [                 # F control lower hole, winds V-hole (2,2)
    (5.5, 1.5, 0, 2),
    (5, 1.5, 2.5, 2.5), (4, 1.5, 2.5, 2.5), (3, 1.5, 2.5, 2.5), (2, 1.5, 2.5, 2.5),
    (1.5, 1.5, 3, 4),
    (1.5, 2, 4.5, 4.5),
    (2, 2.5, 4.5, 4.5), (3, 2.5, 4.5, 4.5), (4, 2.5, 4.5, 4.5), (5, 2.5, 4.5, 4.5),
    (5.5, 2.5, 5, 6),
]


class MixedCNOTModel:
    """Minimal model exposing the mixed-braid CNOT to run_error_corrected."""

    def __init__(self):
        self.s1, self.s2, self.N = 9, 6, 2
        self.layer = 6
        self.qubit_basis = ["V", "F"]          # q0 target V, q1 control F
        self.qubits_index_coordinates = [(0, [2, 2]), (0, [2, 4]),
                                         (1, [6, 2]), (1, [6, 4])]
        self.physical_pauli_chain = False
        self.gate = [("CNOT_mixed", (1, 0, 0))]
        self.left_out_stabilizers = []
        self._mixed_cnot = {
            "tubes": Q0 + Q1_A_BRAID + Q1_B,
            "control": 1, "target": 0,
            "out_x": 5.5, "out_ylo": 2.5, "out_yhi": 3.5,   # moved lower hole
        }

    def get_defect_tubes_primal(self):
        return {}

    def get_defect_tubes_dual(self):
        return {}

    def get_left_out_stabilizers(self):
        return self.left_out_stabilizers

    def get_gates(self):
        return self.gate


def footprint(inb, outb, shots=4):
    m = MixedCNOTModel()
    m._capture_surfaces = True
    res = run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m,
        noise_variance=0.0, noise_type="physical", shots=shots,
        input_logical_basis=inb, output_logical_basis=outb, verbose=False)
    cap = m._captured
    xsplit = 4.0                        # q0 at x=2 (west), q1 at x=6 (east)
    # For X the correlation surface is a narrow line -> read z=0. For Z it is
    # a wide dual membrane on half-integer planes -> read the input dual plane.
    z_in = 0.0 if inb == "X" else 0.5
    touched = []
    for surf in cap["surfaces"]:
        sup = [p for p in surf if abs(p[2] - z_in) < 1e-6]
        s = set()
        if any(p[0] < xsplit for p in sup):
            s.add(0)
        if any(p[0] >= xsplit for p in sup):
            s.add(1)
        touched.append(s)
    e = [sum(1 for r in res if r["logical_outcomes"][q]["error"] != 0)
         for q in range(2)]
    return touched, e, len(res)


def main():
    print("=== Mixed-braid CNOT through run_error_corrected (p=0) ===")
    print("Expected CNOT(control=q1, target=q0):")
    print("  X-sector: surf[q0]->{0},   surf[q1]->{0,1}   (X̄_1 -> X̄_0 X̄_1)")
    print("  Z-sector: surf[q0]->{0,1}, surf[q1]->{1}     (Z̄_0 -> Z̄_0 Z̄_1)\n")
    for inb, outb in [("X", "X"), ("Z", "Z")]:
        t, e, n = footprint(inb, outb)
        print(f"  {inb}->{outb}:  surf[q0]->{sorted(t[0])}  surf[q1]->{sorted(t[1])}"
              f"   (errors q0={e[0]}, q1={e[1]}/{n})")
    print("\nX-sector is the decisive proof (narrow surfaces): X̄_1 spreads to "
          "both\n=> real CNOT, not the all-V braid's identity/X-only channel.")


if __name__ == "__main__":
    main()
