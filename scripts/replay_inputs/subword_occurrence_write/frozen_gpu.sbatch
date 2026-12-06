#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
for domain in dev darwin dickens doyle; do
    "$python" -B frozen_lm.py . "$domain" --device cuda --threads 2
done
