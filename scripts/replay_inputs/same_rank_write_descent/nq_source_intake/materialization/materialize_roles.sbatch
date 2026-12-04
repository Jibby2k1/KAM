#!/bin/bash
#SBATCH --job-name=kam-nq-learning-roles
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 3 ]]
for pin in "$@"; do
    [[ "$pin" =~ ^[a-f0-9]{64}$ ]]
done
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
cd "$SLURM_SUBMIT_DIR"
printf '%s  ISSUE.sha256\n' "$1" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c ISSUE.sha256
source ./check_stage.sh
check_materialization_stage "$1"
registration=$outer/authority/registration.json
python -BWerror build_registration.py --protocol "$stage/PROSPECT.md" --source-seal-sha256 "$2" \
    --verify-registration "$registration" "$3" >/dev/null
python -BWerror fixture_build_registration.py >&2
python -BWerror fixture_learning_roles.py >&2
exec python -BWerror materialize_learning_roles.py --protocol "$stage/PROSPECT.md" \
    --protocol-sha256 7d12413ee2c46fcb9acf0a11b936b2084a5ae6fbdcf26f90e6a85d525161b10a \
    --registration "$registration" --registration-sha256 "$3" \
    --source-seal-dir "$intake/results/intake-54257032" --source-seal-sha256 "$2" \
    --authority "$acquisition/hf/hf-default-train.authority.v2.json" \
    --appended-shards "$base/kam_nq_write_learning_source_members_v1" --intake-key "$intake/authority/intake-key.bin" \
    --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" --out "$outer/results/materialized-$SLURM_JOB_ID"
