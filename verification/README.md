# verification/: regressions for the paper's gates and decoder

| Script | What it checks |
| --- | --- |
| `_dbg_io_matrix.py` | p = 0 decoder matrix over I/O bases, with honesty controls. Run after any change to `utils/`. |
| `test_cube_checks.py` | exact Stim tests of the full-boundary checks and exact distances |
| `test_noise_model_v2.py` | the v2 GKP noise model |
| `_dbg_hft.py`, `_dbg_hft_pipeline.py` | fault-tolerant arch Hadamard: Stim test, distances, p = 0 pipeline |
| `_dbg_hbothstrands_*.py` | arch Hadamard mechanism, walk-back, H·H stack, pipeline |
| `rebit_s_ft_composite.py`, `_dbg_rebit_s_dual_arch_pipeline.py` | rebit S̄ (dual form): truth table and p = 0 pipeline at d = 6, 9, 12 |
| `rebit_s_dual_arch_composite.py`, `_smoke_rebit_s_dual_arch_gkp.py`, `_dbg_hbs_arch_ftarget.py`, `test_hcut_braidback_ftarget.py`, `rebit_s_mirror_braid.py`, `rebit_s_mixed_braid.py` | the parts of S̄: dual-target H, mixed braid |
| `magic_injection.py`, `_dbg_injection_pipeline.py`, `distill_15to1.py` | state injection and 15-to-1 distillation |
| `_dbg_y_readout.py`, `_dbg_y_channel_verifier.py` | logical Ȳ readout |
| `verify_d_scaling.py` | geometry audit per d |

The other files here are helpers these scripts import. `reference/noise_model_v1.py`
is the original noise model that `test_noise_model_v2.py` checks the v1 option against.
