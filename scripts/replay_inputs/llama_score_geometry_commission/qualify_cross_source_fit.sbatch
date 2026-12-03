#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$1
retained=$2
shift 2
cd "$stage"
sha256sum -c --quiet CROSS_FIT_STAGE.sha256
b="/blue/bala1s/$USER"
natural="$b/kam_nonlinear_natural"
binding="$b/kam_evidence_binding_nov30_v1/frozen"
model="$b/kam_llama3_factorial_v1"
ancestor="$b/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278/ancestor"
module load pytorch/2.8.0
# The PyTorch module supplies the model import dependencies. This environment supplies PyArrow.
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
read -r held_pin _ < <(sha256sum "$retained/held.private.json")
read -r develop_pin _ < <(sha256sum "$retained/development.private.json")
python -B - "$retained/qualification.safe.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    receipt = json.load(handle)
assert receipt["qualified"] is True
assert receipt["requested_roles"] == {"held": 96, "development": 8}
assert receipt["counts"]["held"]["qualified"] == 96
assert receipt["counts"]["development"]["qualified"] == 8
PY
args=()
shopt -s nullglob
for receipt in "$stage"/public-reservations/*.json "$stage"/public-reservations/*.json.gz; do
    args+=(--reserve "$receipt")
done
for receipt in "$binding"/{train,validation,test,native,twowiki-controlled,twowiki-native,hotpot-unseen-train,binding-manifest}.json; do
    test -s "$receipt"
    args+=(--reserve "$receipt")
done
for run in coverage_gate_v1 dataset_breadth_v1 link_feature_ablation_v1 link_noise_training_v1 link_noise_v1 matched_pools_v1 native_twowiki_v1; do
    test -d "$natural/$run"
done
for archive in "$natural"/native_twowiki* "$natural"/sentence_verifier* "$natural"/{coverage_gate_v1,dataset_breadth_v1,link_feature_ablation_v1,link_noise_training_v1,link_noise_v1,matched_pools_v1}; do
    files=("$archive"/twowiki*.json "$archive"/twowiki*.json.gz)
    if [[ ${archive##*/} == native_twowiki* ]]; then
        files=("$archive"/*.json "$archive"/*.json.gz)
    fi
    for receipt in "${files[@]}"; do args+=(--reserve "$receipt"); done
done
for archive in "$b"/kam_binding_*_nov30_v1 "$b"/kam_one_pass_binding_readout_nov30_v1 "$b"/kam_native_latent_routes_nov30_v1; do
    while IFS= read -r -d '' receipt; do
        args+=(--reserve "$receipt")
    done < <(find "$archive" -maxdepth 3 -type f ! -name '._*' \
        \( -name '*manifest.json' -o -name '*twowiki*.json' -o -name '*twowiki*.json.gz' \) -print0)
done
exec python -B qualify_cross_source_fit.py --train "$stage/2wiki-train.parquet" \
    --dev "$natural/cross_dataset_wikipedia_v1/twowiki.parquet" --tokenizer "$model/model/tokenizer.json" \
    --prior-ids "$stage/prior-ids-plus-2wiki.txt" --held "$retained/held.private.json" --held-pin "$held_pin" \
    --development "$retained/development.private.json" --development-pin "$develop_pin" --out "$stage" \
    "${args[@]}" "$@"
