#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# < 8 )); then
  printf 'Expected phase stage stage-pin E364-stage E357-stage E332-stage E364-safe E357-safe and phase arguments.\n' >&2
  exit 2
fi
phase=$1
stage=$(cd "$2" && pwd)
pin=$3
parent364=$(cd "$4" && pwd)
parent357=$(cd "$5" && pwd)
parent332=$(cd "$6" && pwd)
safe364=$(realpath "$7")
safe357=$(realpath "$8")
shift 8
cd "$stage"
printf '%s  E377_STAGE.sha256\n' "$pin" | sha256sum --check --quiet
sha256sum --check --quiet E377_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec timeout --signal=TERM --kill-after=3s 650s python -B run_e377.py "$phase" \
  --stage-pin "$pin" --e364-stage "$parent364" --e357-stage "$parent357" \
  --e332-stage "$parent332" --e364-result "$safe364" --e357-result "$safe357" "$@"
