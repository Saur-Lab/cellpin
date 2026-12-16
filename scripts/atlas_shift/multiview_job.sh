#!/usr/bin/env bash
set -euo pipefail
stage=$1
root=$2
python=$3
snapshot="$root/snapshot"
export PYTHONPATH="$snapshot/src"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export NUMBA_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MPLCONFIGDIR="$root/cache/mpl-${SLURM_JOB_ID:-local}"
export NUMBA_CACHE_DIR="$root/cache/numba-${SLURM_JOB_ID:-local}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
if [[ "$stage" == publication ]]; then
  exec "$python" -u "$snapshot/scripts/atlas_shift/multiview_report.py" --root "$root"
elif [[ "$stage" == spatial_full ]]; then
  exec "$python" -u "$snapshot/scripts/atlas_shift/multiview_spatial.py" --root "$root"
else
  exec bash "$snapshot/scripts/atlas_shift/schedule_job.sh" "$stage" "$root" "$python"
fi
