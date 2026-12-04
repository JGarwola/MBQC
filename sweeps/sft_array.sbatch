#!/bin/bash
# SLURM array for the S benchmark: task i runs line i + 1 of the job file
# (one sft_worker.py command). The worker skips finished chunks, so
# resubmitting resumes. A d = 12 job peaks at about 17 GB of memory.
#
# Example, from the repository root:
#   MBQC_PYTHON=/path/to/env/bin/python python3 sweeps/gen_sft_jobs.py --d 12 > results/sft_jobs_d12.txt
#   sbatch --array=0-63%6 --partition=<partition> \
#       --export=ALL,JOBS=results/sft_jobs_d12.txt sweeps/sft_array.sbatch
# Size the throttle (%K) so that K x 17 GB fits a node's free memory.
# Set MBQC_GF2_CACHE and MBQC_STIM_CACHE (below) to a folder the compute
# nodes can write to; the defaults are under ~/.cache.
#SBATCH --job-name=sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --output=logs/sft/slurm_%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mpl_$SLURM_JOB_ID PYTHONDONTWRITEBYTECODE=1
export MBQC_GF2_CACHE=${MBQC_GF2_CACHE:-$HOME/.cache/mbqc_gf2}
export MBQC_STIM_CACHE=${MBQC_STIM_CACHE:-$HOME/.cache/mbqc_stim_ref}
cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS")
echo "$(hostname) $cmd"
eval "$cmd"
