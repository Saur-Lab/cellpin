#!/usr/bin/env bash
set -euo pipefail
mode=$1
root=$2
snapshot="$root/snapshot"
python="$3"
export PYTHONPATH="$snapshot/src"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="$root/cache/matplotlib-${SLURM_JOB_ID:-local}"
export NUMBA_CACHE_DIR="$root/cache/numba-${SLURM_JOB_ID:-local}"
config="$snapshot/config.json"
code="$snapshot/scripts/atlas_shift"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
case "$mode" in
  preflight)
    "$python" "$code/preflight.py" --config "$config" --out "$root/preflight.json"
    "$python" "$code/smoke.py" --config "$config" --out "$root/smoke-gpu" --device cuda
    ;;
  prepare)
    "$python" "$code/prepare.py" --config "$config" --out "$root/data"
    "$python" "$code/calibrate.py" --config "$config" --data "$root/data" --out "$root/calibration"
    ;;
  train)
    "$python" "$code/train.py" --config "$config" --data "$root/data" --calibration "$root/calibration/calibration.json" --out "$root/runs" --task "$SLURM_ARRAY_TASK_ID"
    run_name=$("$python" -c 'import json,sys; c=json.load(open(sys.argv[1])); i=int(sys.argv[2]); print(c["arms"][i//len(c["seeds"])] + "_seed" + str(c["seeds"][i%len(c["seeds"])]))' "$config" "$SLURM_ARRAY_TASK_ID")
    "$python" "$code/evaluate.py" --config "$config" --data "$root/data" --calibration "$root/calibration/calibration.json" --run "$root/runs/$run_name"
    ;;
  report)
    "$python" "$code/report.py" --config "$config" --root "$root"
    ;;
  *) echo "Unknown stage: $mode" >&2; exit 2 ;;
esac
