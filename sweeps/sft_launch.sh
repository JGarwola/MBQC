#!/bin/bash
# Launcher for the fault-tolerant S noisy benchmark on one machine.
#
# Phase 1 runs one job per geometry (d, case), so the correlation-surface
# (utils/gf2.py) and Stim reference caches are filled once before workers
# share them. Phase 2 runs the rest, one distance at a time, with a
# per-distance parallelism (memory, not cores, is the limit at d = 12).
# The worker skips finished chunks, so rerunning resumes.
#
# Usage: sweeps/sft_launch.sh P6 P9 P12   (parallel jobs at d = 6, 9, 12)
# Set MBQC_PYTHON to the interpreter of your environment (default python3).
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P6=${1:-4}; P9=${2:-3}; P12=${3:-2}
mkdir -p logs/sft results
"${MBQC_PYTHON:-python3}" sweeps/gen_sft_jobs.py > results/sft_jobs.txt
echo "$(date) start: $(wc -l < results/sft_jobs.txt) jobs, P = $P6 $P9 $P12"

# first job of each geometry: lowest sigma_0, one per (case, d)
awk '{k = $4 " " $6; if (!(k in seen)) {seen[k] = 1; print}}' results/sft_jobs.txt \
    > results/sft_warm.txt
for d in 6 9 12; do
    P=$([ $d = 6 ] && echo $P6 || ([ $d = 9 ] && echo $P9 || echo $P12))
    grep -- "--d $d " results/sft_warm.txt | xargs -P "$P" -I{} bash -c '{} >> logs/sft/bench.log 2>&1'
    echo "$(date) warm d=$d done"
done
for d in 6 9 12; do
    P=$([ $d = 6 ] && echo $P6 || ([ $d = 9 ] && echo $P9 || echo $P12))
    grep -- "--d $d " results/sft_jobs.txt | xargs -P "$P" -I{} bash -c '{} >> logs/sft/bench.log 2>&1'
    echo "$(date) d=$d done"
done
echo "$(date) SFT_DONE"
