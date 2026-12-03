#!/bin/bash
set -euo pipefail
umask 077
r=$1
pin=$2
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
prior=/blue/bala1s/rvalle1/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278
cd "$r"
printf '%s  %s\n' "$pin" commission.py | sha256sum -c --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$prior/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
python -B commission.py --root "$model" --safe "$r/commission.safe.json"
