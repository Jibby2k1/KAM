#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 2 && "$1" =~ ^(acquire|census)$ && "$2" =~ ^[a-f0-9]{64}$ ]]
phase=$1
stage_pin=$2
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
acquisition=$base/kam_nq_publisher_train_hf_v1
correction=$base/kam_nq_publisher_train_hf_census_v2
archived=$base/kam_nq_upstream_issuer_v1
prior=$base/kam_nq_source_span_confirm_source_v1
authority=$acquisition/hf/hf-default-train.authority.v2.json
extension=$base/kam_nq_source_capacity_prefix27_data_v1
outputs=$base/kam_nq_source_capacity_prefix27_results_v1
ledger=$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json
prospect_sha=bf7bbab06c8d0a24ddcd00601988d4e6566b851407d628e54f7e95df72a134be
authority_sha=e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$prospect_sha" PROSPECT.md "$authority_sha" "$authority" \
  eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$acquisition/SOURCE.sha256" \
  7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845 "$correction/SOURCE.sha256" \
  09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db "$archived/SOURCE.sha256" \
  | sha256sum --strict --quiet -c
for source in "$stage" "$correction" "$acquisition" "$archived"; do
  (cd "$source" && sha256sum --strict --quiet -c SOURCE.sha256)
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$correction:$acquisition:$acquisition/hf:$archived:$archived/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error fixture_prefix27_capacity.py
if [[ "$phase" == acquire ]]; then
  exec bash ./acquire_prefix27.sh "$authority" "$extension"
fi
exec python -B -W error prefix27_capacity.py --prospect PROSPECT.md --prospect-sha256 "$prospect_sha" \
  --authority "$authority" --old-shards "$acquisition/shards" --new-shards "$extension" \
  --nq-manifests "$acquisition/manifests" --extra-ledger "$ledger" \
  --old-capacity "$correction/census-54146544/source-capacity.safe.json" \
  --old-seal-dir "$prior/sealed-54151946" --old-key "$prior/membership-key.bin" \
  --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
  --out "$outputs/prefix27-capacity-$SLURM_JOB_ID.safe.json"
