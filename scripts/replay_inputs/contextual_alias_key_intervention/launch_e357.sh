#!/usr/bin/env bash
set -euo pipefail
umask 077
case $# in
  0|1|2|3) printf 'Expected phase, stage, stage pin, and E332-source stage.\n' >&2; exit 2;;
esac
phase=$1
workspace=$(cd "$2" && pwd)
pin=$3
ancestor=$(cd "$4" && pwd)
shift 4
cd "$workspace"
printf '%s  E357_STAGE.sha256\n' "$pin" | sha256sum --check --quiet
sha256sum --check --quiet E357_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e357.py --stage-pin "$pin" --e332-stage "$ancestor" "$phase" "$@"
