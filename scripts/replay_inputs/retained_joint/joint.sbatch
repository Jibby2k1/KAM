#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
stage="${2:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
seeds=(881431 881449 881461)
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B train.py "$stage" . --device cuda --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
