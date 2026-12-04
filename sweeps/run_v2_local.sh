#!/bin/bash
# Run the v2 (corrected noise model) benchmark campaign on one machine.
#
#   sweeps/run_v2_local.sh [JOBFILE] [P]
#
# JOBFILE  one shell command per line (default: results/v2_jobs_local.txt,
#          from `python3 sweeps/gen_v2_jobs.py --profile local`)
# P        parallel workers (default: nproc)
# PYTHON   interpreter for the workers (default: python3)
#
# Every worker skips chunk files already on disk, so re-running this script
# resumes an interrupted campaign.  Progress: results/v2_local.log.
cd "$(dirname "$0")/.." || exit 1
JOBS=${1:-results/v2_jobs_local.txt}
P=${2:-$(nproc)}
PYTHON=${PYTHON:-python3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QISKIT_PARALLEL=FALSE
export MBQC_NOISE_MODEL=v2
LOG=results/v2_local.log
echo ">>> $(date) start: $(wc -l < "$JOBS") jobs from $JOBS at -P $P" >> "$LOG"
sed "s#^python3 #$PYTHON #" "$JOBS" |
  xargs -d '\n' -P "$P" -I CMD bash -c 'CMD >> results/v2_local.log 2>&1 || echo "FAILED: CMD" >> results/v2_local.log'
echo ">>> $(date) done" >> "$LOG"
