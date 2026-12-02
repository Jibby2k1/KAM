#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# < 3 )); then
  printf 'Expected phase final-stage final-pin and frozen owner arguments.\n' >&2
  exit 2
fi
phase=$1
stage=$(cd "$2" && pwd)
pin=$3
shift 3
cd "$stage"
printf '%s  E377_FINAL_STAGE.sha256\n' "$pin" | sha256sum --check --quiet
sha256sum --check --quiet E377_FINAL_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec timeout --signal=TERM --kill-after=3s 650s python -B run_final_e377.py "$phase" --final-pin "$pin" "$@"
