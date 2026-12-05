#!/bin/bash
#SBATCH --job-name=kam-nq-nuisance-eng
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 4 ]]
for pin in "$@"; do [[ "$pin" =~ ^[a-f0-9]{64}$ ]]; done
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
[[ "$2" == 6721818bd75cbc64815aadf7ebbe755a06196aff89007d862abdc040d9abd2a2 && "$3" == 580052ada34bfdd38e049c89285f0b5e8304d9b987812ecf34968537298c21e8
    && "$4" == 532c0630026ee1ce49c5c8d554539c84a25fe3e3a3b58c470e916f46a69a8881 ]]
cd "$SLURM_SUBMIT_DIR"
printf '%s  ISSUE.sha256\n' "$1" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c ISSUE.sha256
source ./stage_checks.sh
check_nuisance_materializer "$1" "$2"
registration=$owner/authority/engineering-registration.json
python -BWerror fixture_materialize_nuisance_role.py >&2
python -BWerror fixture_build_nuisance_registration.py >&2
python -BWerror build_nuisance_registration.py --role engineering --protocol "$stage/PROSPECT.md" \
    --protocol-sha256 "$2" --source-seal-sha256 "$3" \
    --verify-registration "$registration" "$4" >/dev/null
exec python -BWerror materialize_nuisance_role.py --role engineering --protocol "$stage/PROSPECT.md" \
    --protocol-sha256 "$2" --registration "$registration" --registration-sha256 "$4" \
    --source-dir "$nuisance/results/replay-54272101" --source-seal-sha256 "$3" \
    --authority "$acquisition/hf/hf-default-train.authority.v2.json" \
    --appended-shards "$base/kam_nq_write_learning_source_members_v1" \
    --fresh-key "$nuisance/authority/fresh-key.bin" --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --out "$owner/results/engineering-$SLURM_JOB_ID"
