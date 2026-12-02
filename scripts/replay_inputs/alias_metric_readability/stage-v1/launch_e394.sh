#!/usr/bin/env bash
set -euo pipefail
umask 077
phase=$1
stage=$(cd "$2" && pwd)
pin=$3
shift 3
cd "$stage"
printf '%s  E394_STAGE.sha256\n' "$pin" | sha256sum --check --quiet
sha256sum --check --quiet E394_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec timeout --signal=TERM --kill-after=3s 500s python -B run_e394.py "$phase" --pin "$pin" "$@"
