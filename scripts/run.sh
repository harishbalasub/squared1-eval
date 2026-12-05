#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD:$PWD/third_party/robosuite:$PWD/third_party/robomimic:$PWD/third_party/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
exec python "$@"
