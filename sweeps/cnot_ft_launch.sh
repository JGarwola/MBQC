#!/bin/bash
# Launcher for the CNOT_ft noisy benchmark on one machine.
#
# Phase 1 runs one job per geometry (d, case, basis), so the correlation-
# surface (utils/gf2.py) and Stim reference caches are filled once before
# workers share them. Phase 2 runs the rest, one distance at a time, with a
# per-distance parallelism (memory, not cores, is the limit at d = 12).
# The worker skips finished chunks, so rerunning resumes.
#
# Usage: sweeps/cnot_ft_launch.sh P6 P9 P12   (parallel jobs at d = 6, 9, 12)
# Set MBQC_PYTHON to the interpreter of your environment (default python3).
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P6=${1:-4}; P9=${2:-3}; P12=${3:-2}
mkdir -p logs/ftb results
"${MBQC_PYTHON:-python3}" sweeps/gen_cnot_ft_jobs.py > results/cnot_ft_jobs.txt
echo "$(date) start: $(wc -l < results/cnot_ft_jobs.txt) jobs, P = $P6 $P9 $P12"

# first job of each geometry: lowest sigma_0, one per (d, case, basis)
awk '{k = $4 " " $6 " " $8; if (!(k in seen)) {seen[k] = 1; print}}' results/cnot_ft_jobs.txt \
    > results/cnot_ft_warm.txt
for d in 6 9 12; do
    P=$([ $d = 6 ] && echo $P6 || ([ $d = 9 ] && echo $P9 || echo $P12))
    grep -- "--d $d " results/cnot_ft_warm.txt | xargs -P "$P" -I{} bash -c '{} >> logs/ftb/bench.log 2>&1'
    echo "$(date) warm d=$d done"
done
for d in 6 9 12; do
    P=$([ $d = 6 ] && echo $P6 || ([ $d = 9 ] && echo $P9 || echo $P12))
    grep -- "--d $d " results/cnot_ft_jobs.txt | xargs -P "$P" -I{} bash -c '{} >> logs/ftb/bench.log 2>&1'
    echo "$(date) d=$d done"
done
echo "$(date) BENCH_DONE"
