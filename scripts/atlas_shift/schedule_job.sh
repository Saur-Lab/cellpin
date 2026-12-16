#!/usr/bin/env bash
set -euo pipefail
stage=$1
root=$2
python=$3
snapshot=${4:-"$root/snapshot"}
export PYTHONPATH="$snapshot/src"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="$root/cache/mpl-${SLURM_JOB_ID:-local}"
export NUMBA_CACHE_DIR="$root/cache/numba-${SLURM_JOB_ID:-local}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
case "$stage" in
  train|evaluate)
    exec "$python" -u "$snapshot/scripts/atlas_shift/schedule_sweep.py" "$stage" --root "$root" --task "$SLURM_ARRAY_TASK_ID"
    ;;
  existing_figures|new_figures)
    exec "$python" -u "$snapshot/scripts/atlas_shift/schedule_figures.py" --root "$root" --task "$SLURM_ARRAY_TASK_ID" --group "$stage"
    ;;
  report)
    exec "$python" -u "$snapshot/scripts/atlas_shift/schedule_report.py" --root "$root"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
