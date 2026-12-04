#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 3 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
census=$base/kam_nq_source_capacity_prefix27_v1
acquisition=$base/kam_nq_publisher_train_hf_v1
correction=$base/kam_nq_publisher_train_hf_census_v2
archive=$base/kam_nq_upstream_issuer_v1
prior=$base/kam_nq_source_span_confirm_source_v1
authority=$acquisition/hf/hf-default-train.authority.v2.json
extension=$base/kam_nq_source_capacity_prefix27_data_v1
receipt=$base/kam_nq_source_capacity_prefix27_results_v1/prefix27-capacity-54232371.safe.json
ledger=$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json
result=$base/kam_nq_source_roster_prefix27_results_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md \
  fdd7d47bf28cb86cd2b280bf7e83f32e10ee0c1d6e5a8bc32b402db6abeed35e "$census/SOURCE.sha256" \
  4fd99dab15ece1db7e4c44987913b63bf07d9cbb6a9f08e0f1c2a6ebf15cd47c "$receipt" \
  eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$acquisition/SOURCE.sha256" \
  7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845 "$correction/SOURCE.sha256" \
  09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db "$archive/SOURCE.sha256" | sha256sum --strict --quiet -c
for source in "$stage" "$census" "$correction" "$acquisition" "$archive"; do
  (cd "$source" && sha256sum --strict --quiet -c SOURCE.sha256)
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$census:$correction:$acquisition:$acquisition/hf:$archive:$archive/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BWerror "$census/fixture_prefix27_capacity.py" >&2
python -BWerror fixture_prefix27_role_issuer.py --public-receipt "$receipt" >&2
exec python -BWerror prefix27_role_issuer.py \
  --role-protocol "$stage/PROSPECT.md" --role-protocol-sha256 "$2" \
  --capacity-protocol "$census/PROSPECT.md" --capacity-receipt "$receipt" \
  --authority "$authority" --old-shards "$acquisition/shards" --new-shards "$extension" \
  --nq-manifests "$acquisition/manifests" --extra-ledger "$ledger" \
  --old-capacity "$correction/census-54146544/source-capacity.safe.json" \
  --old-seal-dir "$prior/sealed-54151946" --old-key "$prior/membership-key.bin" \
  --role-key "$result/authority/roster-key.bin" --role-key-sha256 "$3" \
  --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
  --out "$result/roster-$SLURM_JOB_ID" --seal-membership
