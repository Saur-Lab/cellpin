#!/usr/bin/env bash
set -euo pipefail
stage=$1
root=$2
python=$3
snapshot="$root/snapshot"
export PYTHONPATH="$snapshot/src"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export NUMBA_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MPLCONFIGDIR="$root/cache/mpl-${SLURM_JOB_ID:-local}"
export NUMBA_CACHE_DIR="$root/cache/numba-${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="$root/cache/xdg"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME"
cd "$snapshot/scripts/atlas_shift"
case "$stage" in
  noise) exec "$python" -u noise_calibrate.py --root "$root" ;;
  report) exec "$python" -u noise_campaign.py report --root "$root" --final ;;
  *) exec "$python" -u noise_campaign.py "$stage" --root "$root" --task "$SLURM_ARRAY_TASK_ID" ;;
esac
