# diagnostics/: exact tools for the fault-tolerant gates

`ft/` holds the tools that gate every launch and measure the gates' distance:

| Script | Use |
| --- | --- |
| `clearance.py`, `h_clearance.py`, `s_clearance.py` | rule-based geometry checks of CNOT_ft, the arch H and S̄. Must pass before anything runs. |
| `choi.py` | exact Choi-state test of a gate |
| `cnot_ft.py`, `cnot_diag.py` | CNOT_ft models, distances and footprints |
| `s_distance.py`, `hh_gap.py`, `corecount.py` | S̄ distances, H·H gap, silent core qubits |

The `*.log` files in `ft/` are records of runs of these tools.
`_proto_h.py` is a helper imported by `verification/hadamard_logical_verifier.py`.
