#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
prior=/blue/bala1s/$USER/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$prior/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B certify_captured_banks.py --root "$model" --out "$stage/outward.safe.json"
