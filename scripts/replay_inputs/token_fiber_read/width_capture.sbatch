#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
read -r -a names < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" shards.txt)
"$python" -B capture_width.py . "${2:?}" distil "${names[@]}" --device cuda
"$python" -B capture_width.py . "${3:?}" neo "${names[@]}" --device cuda
