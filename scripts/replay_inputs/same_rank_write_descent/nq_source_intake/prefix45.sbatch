#!/bin/bash
#SBATCH --job-name=kam-nq-prefix45-intake
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 4 ]]
for pin in "$@"; do
    [[ "$pin" =~ ^[a-f0-9]{64}$ ]]
done
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
[[ "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
export CUDA_VISIBLE_DEVICES=""

base=/blue/uf-dsi/$USER
outer=$base/kam_nq_write_learning_intake_cpu_v1
stage=$outer/source
census=$base/kam_nq_source_capacity_prefix27_v1
roster_source=$base/kam_nq_source_roster_prefix27_v1
acquisition=$base/kam_nq_publisher_train_hf_v1
correction=$base/kam_nq_publisher_train_hf_census_v2
archive=$base/kam_nq_upstream_issuer_v1
initial=$base/kam_nq_source_span_confirm_source_v1
old_roster=$base/kam_nq_source_roster_prefix27_results_v1
old_capacity=$base/kam_nq_source_capacity_prefix27_results_v1/prefix27-capacity-54232371.safe.json
acq45=$base/kam_nq_write_learning_source_v1
key=$outer/authority/intake-key.bin
result=$outer/results/intake-$SLURM_JOB_ID

[[ "$stage" == "$SLURM_SUBMIT_DIR" ]]
for directory in "$outer" "$stage" "$outer/authority" "$outer/results"; do
    [[ -O "$directory" && ! -L "$directory" && -d "$directory" && "$(stat -c %a "$directory")" =~ ^2?700$ ]]
done
cd "$stage"
printf '%s  %s\n' "$1" INTAKE.sha256 \
  f6b3ee9859d8fafa1c7473300caa60638cde7425fd68a4d1bc804eff7646b974 PROSPECT.md \
  313ed7f5cd32ebd90d725fa1327a75c1c6c86a570eedc906ff12fec333e905d7 acquire_members.py \
  65907f7b6b380656d07d04165e2451107e8a1cf6f9e7bcc036bb4b57f5709b71 "$roster_source/SOURCE.sha256" \
  fdd7d47bf28cb86cd2b280bf7e83f32e10ee0c1d6e5a8bc32b402db6abeed35e "$census/SOURCE.sha256" \
  eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$acquisition/SOURCE.sha256" \
  7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845 "$correction/SOURCE.sha256" \
  09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db "$archive/SOURCE.sha256" \
  1d2abc77993c88fa4c176ae1edb573fa893336eba5dd0fe64f84003d0ec2614d "$acq45/SOURCE.sha256" \
  | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c INTAKE.sha256
for source in "$roster_source" "$census" "$correction" "$acquisition" "$archive" "$acq45"; do
    (cd "$source" && sha256sum --strict --quiet -c SOURCE.sha256)
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$roster_source:$census:$correction:$acquisition:$acquisition/hf:$archive:$archive/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BWerror fixture_verify_predecessor.py >&2
python -BWerror verify_predecessor.py --expected "$2" "$3" >/dev/null
python -BWerror fixture_prefix45_intake.py >&2
exec python -BWerror prefix45_intake.py \
    --protocol "$stage/PROSPECT.md" --authority "$acquisition/hf/hf-default-train.authority.v2.json" \
    --old-shards "$acquisition/shards" --extension27-shards "$base/kam_nq_source_capacity_prefix27_data_v1" \
    --extension45-shards "$base/kam_nq_write_learning_source_members_v1" \
    --nq-manifests "$acquisition/manifests" \
    --extra-ledger "$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json" \
    --old-capacity "$correction/census-54146544/source-capacity.safe.json" \
    --old-seal-dir "$initial/sealed-54151946" --old-key "$initial/membership-key.bin" \
    --capacity27 "$old_capacity" --reservation27-dir "$old_roster/roster-54250303" \
    --reservation27-sha256 "$2" --membership27-sha256 "$3" --key27 "$old_roster/authority/roster-key.bin" \
    --intake-key "$key" --intake-key-sha256 "$4" \
    --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" --out "$result" --seal-roles
