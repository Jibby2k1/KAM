#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
phase=$2
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
prior=/blue/bala1s/$USER/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278
source=/blue/uf-dsi/$USER/kam_rare_attention_musique_qualify_v5
original=/blue/uf-dsi/$USER/kam_llama_score_geometry_native_v3
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$prior/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"

case "$phase" in
    build)
        exec python -B keyless_fisher_complement.py --tokenizer "$model/model" \
            --qualification "$source/qualification.safe.json" --parent-role "$source/held.private.json" \
            --primary "$original/fisher-held.private.json" \
            --primary-pin 78eda4963e63666bf0449df5916b50ac311eff45c80409a9e157f99dd1c8bd54 --out "$stage"
        ;;
    measure)
        read -r pin _ < <(sha256sum fisher-complement.private.json)
        exec python -B native_fisher_relative.py --root "$model" --token-pack fisher-complement.private.json \
            --complement-receipt fisher-complement.safe.json --pin "$pin" --layer 16 --width 3 \
            --out fisher-relative.safe.json
        ;;
    *) exit 2 ;;
esac
