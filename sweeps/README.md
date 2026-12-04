# sweeps/: the paper's noise benchmarks

Workers write one JSON per (point, chunk) into `results/` and skip chunks
that already exist, so an interrupted run resumes and more shots are
additive.

| Benchmark | Scripts |
| --- | --- |
| v2 campaign (memory, CNOT, arch H, rebit S, X̄/Z̄, depth sweep) | `gen_v2_jobs.py` → `run_v2_local.sh` → `v2_aggregate.py`; settings `v2_settings.py`, checks `v2_sanity.py`, Stim cache `warm_stim_cache.py`; workers `memory_chunk_worker.py`, `cnot_highstats_worker.py`, `hbs_arch_worker.py`, `rebit_s_dual_worker.py`, `rebit_s_worker.py`, `sq_gate_worker.py` |
| fault-tolerant CNOT (`CNOT_ft`) | `gen_cnot_ft_jobs.py`, `cnot_ft_launch.sh`, `cnot_ft_worker.py` |
| fault-tolerant arch Hadamard | `gen_hft_jobs.py`, `hft_launch.sh`, `hft_worker.py`, `hft_aggregate.py` |
| fault-tolerant rebit S̄ | `gen_sft_jobs.py`, `sft_launch.sh`, `sft_array.sbatch`, `sft_worker.py`, `sft_aggregate.py` |
| fits | `fit_thresholds.py`, `overhead_analysis.py`, `theory_comparison.py` |
| paper figures | `plot_paper_results_single.py`, `plot_mem_layers_paper.py`, `plot_mem_nb_ar.py` (with `plot_mem_nb.py`), `plot_paper_rebit_s_dual.py`, `plot_splitter_types_v2.py`; house style `paper_style.py` |

Plot with `MBQC_RESULTS_TAG=_v2` to use the v2 data. Paper figures are
written into `paper/figures/`, the others into `figures/`.

The job generators write one shell command per line. Each line starts with
the interpreter in `MBQC_PYTHON`, or with the Python that runs the
generator. The launchers (`*_launch.sh`) run a job list on one machine, and
`sft_array.sbatch` is a SLURM array template for the same lists.
