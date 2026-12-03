#!/bin/bash
set -euo pipefail
umask 077
r=$1
phase=$2
shift 2
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
prior=/blue/bala1s/rvalle1/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278
case "$phase" in
    native_fisher|natural_trial|robust_capture_sharp|build_fit_tape|keyless_fisher_source)
        ;;
    *) exit 2 ;;
esac
cd "$r"
sha256sum -c --quiet NATIVE_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$prior/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
if [[ "$phase" == keyless_fisher_source ]]; then
    python -B "$phase.py" --tokenizer "$model/model" "$@"
else
    python -B "$phase.py" --root "$model" "$@"
fi
