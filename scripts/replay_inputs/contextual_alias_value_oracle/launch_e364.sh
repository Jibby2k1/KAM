#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# < 6 )); then
  printf 'Expected phase, stage, stage pin, E357 stage, E332 stage, and E357 safe aggregate.\n' >&2
  exit 2
fi
phase=$1
stage=$(cd "$2" && pwd)
pin=$3
e357=$(cd "$4" && pwd)
e332=$(cd "$5" && pwd)
aggregate=$(realpath "$6")
shift 6
cd "$stage"
printf '%s  E364_STAGE.sha256\n' "$pin" | sha256sum --check --quiet
sha256sum --check --quiet E364_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e364.py --stage-pin "$pin" --e357-stage "$e357" --e332-stage "$e332" \
  --e357-result "$aggregate" "$phase" "$@"
