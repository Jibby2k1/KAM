#!/bin/bash
#SBATCH --job-name=kam-nq-nuisance-eval-source
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 3 && "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
for pin in "$@"; do [[ "$pin" =~ ^[0-9a-f]{64}$ ]]; done
eval_manifest=$1
eval_wrapper=$2
engineering_registry=$3
eval_prospect=70d97ad9bc256d49ff6290ebb7390570be642274707e6a9d7c662f08bfefbe71
source_pin=580052ada34bfdd38e049c89285f0b5e8304d9b987812ecf34968537298c21e8
eval_registration=eb15bec46f08b76278749bc909090f10c5ce44730978863ad8dfbe56e1ff9dd5
engineering_manifest=96bb23d898dcb77d9e83cd5cc24d21e91e3bcc62a68456ac37181a540bf7bc42
engineering_prospect=6721818bd75cbc64815aadf7ebbe755a06196aff89007d862abdc040d9abd2a2
base=/blue/uf-dsi/$USER
eval_root=$base/kam_nq_nuisance_evaluation_materialization_v1
eval_stage=$eval_root/source
engineering=$base/kam_nq_nuisance_engineering_materialization_v1/source
scorer=$base/kam_nq_nuisance_weight_dose_native_v1
[[ "${SLURM_SUBMIT_DIR:?}" == "$eval_stage" ]]
for directory in "$eval_root" "$eval_stage" "$eval_root/authority" "$eval_root/logs" "$eval_root/results" "$scorer"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c '%a' "$directory")" == 700 ]]
done
cd "$eval_stage"
printf '%s  %s\n' "$eval_manifest" ISSUE.sha256 "$eval_wrapper" nuisance_evaluation_materialize.sbatch \
    "$eval_prospect" PROSPECT.md "$eval_registration" "$eval_root/authority/evaluation-registration.json" \
    "$engineering_manifest" "$engineering/ISSUE.sha256" \
    f3e7e72d2347bc5159471c317713c41ef75d3fa79daaa34492331a7aaf48d5c6 "$engineering/stage_checks.sh" \
    8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118 "$scorer/SCORE.sha256" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c ISSUE.sha256
(cd "$scorer" && sha256sum --strict --quiet -c SCORE.sha256)
cd "$engineering"
source ./stage_checks.sh
check_nuisance_materializer "$engineering_manifest" "$engineering_prospect"
cd "$eval_stage"
export PYTHONPATH="$scorer:$PYTHONPATH"
python -BWerror fixture_admit_evaluation_engineering.py >&2
python -BWerror admit_evaluation_engineering.py --scorer-root "$scorer" --registry-sha256 "$engineering_registry"
# The registration verifier may now hash exactly the evaluation pointer. It parses only the safe source receipt.
python -BWerror "$engineering/build_nuisance_registration.py" --role evaluation --protocol "$eval_stage/PROSPECT.md" \
    --protocol-sha256 "$eval_prospect" --source-seal-sha256 "$source_pin" \
    --verify-registration "$eval_root/authority/evaluation-registration.json" "$eval_registration" >/dev/null
exec python -BWerror "$engineering/materialize_nuisance_role.py" --role evaluation \
    --protocol "$eval_stage/PROSPECT.md" --protocol-sha256 "$eval_prospect" \
    --registration "$eval_root/authority/evaluation-registration.json" --registration-sha256 "$eval_registration" \
    --source-dir "$nuisance/results/replay-54272101" --source-seal-sha256 "$source_pin" \
    --authority "$acquisition/hf/hf-default-train.authority.v2.json" \
    --appended-shards "$base/kam_nq_write_learning_source_members_v1" \
    --fresh-key "$nuisance/authority/fresh-key.bin" --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --out "$eval_root/results/materialized-$SLURM_JOB_ID"
