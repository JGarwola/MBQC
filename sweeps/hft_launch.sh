#!/bin/bash
# Launcher for the fault-tolerant Hadamard benchmark on one machine.
# Phase 1 runs the first job of each (case, d) to fill the GF(2) and Stim
# caches; phase 2 runs the rest with P parallel jobs. Finished chunks are
# skipped, so rerunning resumes.
#
# Usage: sweeps/hft_launch.sh P
# Set MBQC_PYTHON to the interpreter of your environment (default python3).
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=${1:-2}
mkdir -p logs results
"${MBQC_PYTHON:-python3}" sweeps/gen_hft_jobs.py > results/hft_jobs.txt
echo "$(date) start: $(wc -l < results/hft_jobs.txt) jobs, P = $P"
awk '{k = $4 " " $6; if (!(k in seen)) {seen[k] = 1; print}}' results/hft_jobs.txt > results/hft_warm.txt
xargs -P "$P" -I{} bash -c '{} >> logs/hft_bench.log 2>&1' < results/hft_warm.txt
echo "$(date) warm done"
xargs -P "$P" -I{} bash -c '{} >> logs/hft_bench.log 2>&1' < results/hft_jobs.txt
echo "$(date) HFT_DONE"
