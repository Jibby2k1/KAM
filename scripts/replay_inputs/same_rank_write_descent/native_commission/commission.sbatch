#!/bin/bash
#SBATCH --job-name=kam-rank-commission
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 4 && "$1" =~ ^[0-9a-f]{64}$ ]]
stage_pin=$1
phase=$2
route=$3
runs=$4
base=/blue/uf-dsi/$USER
stage=$SLURM_SUBMIT_DIR
owner=$base/kam_same_rank_native_generated_v1
[[ "$stage" == "$owner/source" && "$runs" == "$owner/results" ]]
[[ "$SLURM_JOB_PARTITION" == hpg-rtx6000 && "$SLURM_JOB_ACCOUNT" =~ ^(joel\.harley|uf-dsi)$ ]]
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
for directory in "$owner" "$stage" "$runs"; do
    [[ -d "$directory" && ! -L "$directory" && -O "$directory" ]]
    [[ "$(stat -c '%a' "$directory")" =~ ^2?700$ ]]
done
cd "$stage"
printf '%s  %s\n' "$stage_pin" DEPLOY.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c DEPLOY.sha256
sha256sum --strict --quiet -c SOURCE.sha256

extra=()
case "$phase:$route" in
    small:all) ;;
    2k:soft-odd|2k:top4-odd|2k:top4-silu|8k:soft-odd|8k:top4-odd|8k:top4-silu) extra=(--route "$route") ;;
    *) exit 2 ;;
esac
run="$runs/$phase-$route-$SLURM_JOB_ID"
mkdir -m 700 "$run"

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage/scripts/replay_inputs/same_rank_write_descent:$stage/scripts/replay_inputs/live_operator_shape:$stage/scripts/replay_inputs/live_token_fit_loss:$stage/scripts:$stage"
python -BWerror "$stage/native_rank_commission.py" --phase "$phase" "${extra[@]}" \
    --native-helper "$stage/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
    --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
    --fit-authority "$stage/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
    --protocol "$stage/PROSPECT.md" \
    --protocol-sha256 cb8eeda3d5c32aec8089de2f04f03b5b1b7a865953e9899d7ee1121175c82249 \
    --out "$run/result.safe.json"
test "$(stat -c '%a' "$run/result.safe.json")" = 600
