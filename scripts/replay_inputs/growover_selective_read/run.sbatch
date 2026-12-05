#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c INPUTS.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B encode.py sealed.json minilm . train
python -B encode.py sealed.json minilm . dev
python -B evaluate.py fit . sealed.json
sha256sum fit-seal.json
python -B encode.py sealed.json minilm . test
python -B evaluate.py held . sealed.json
sha256sum fit-seal.json results.json
