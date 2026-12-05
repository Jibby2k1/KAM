#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c INPUTS.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B encode.py whole-panels.json relations.json minilm . train
python -B encode.py whole-panels.json relations.json minilm . dev
python -B evaluate.py fit .
sha256sum seal.json
python -B encode.py whole-panels.json relations.json minilm . test
python -B evaluate.py held .
sha256sum seal.json results.json
