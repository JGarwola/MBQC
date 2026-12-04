# results/: data behind the paper

Workers skip chunk files that exist, so these folders are also resume state.
Do not rename files inside them.

| Data | Producer |
| --- | --- |
| `*_v2/`, `*_v2_*.csv`, `*_v2.json`, `v2_*` | v2 campaign (`sweeps/gen_v2_jobs.py`), corrected GKP noise model |
| `cnot_ft_v2/`, `cnot_ft_pilot_wall/` | fault-tolerant CNOT benchmark and its p ≈ 0 pilot |
| `hft_v2/`, `hft_v2_success.csv`, `hft_jobs.txt` | fault-tolerant arch Hadamard benchmark |
| `sft_v2/`, `sft_v2_success.csv`, `sft_jobs*.txt` | fault-tolerant rebit S̄ benchmark (`sweeps/sft_worker.py`, `sft_aggregate.py`; d = 12 ran on the SLURM nodes) |
| `lcount_jobs.txt`, `fmap_pad_jobs.txt` | job lists of the CNOT diagnostics `diagnostics/ft/logical_count.py` and `failure_map.py` (outputs in `cnot_ft_diag/`) |
