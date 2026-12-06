#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c TRAIN.sha256
sha256sum --quiet -c GATE_AUDIT.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(710831 710839 710857)
exec python -B gate_audit.py tape transfer/tape run run "${seeds[SLURM_ARRAY_TASK_ID]}"
