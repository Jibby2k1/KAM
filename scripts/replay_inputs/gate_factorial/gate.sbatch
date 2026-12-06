#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
arms=(881431 881449 881461 pretrained)
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B capture_local.py "${arms[${SLURM_ARRAY_TASK_ID:?}]}" . "${2:?}" --device cuda
