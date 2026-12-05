#!/bin/bash
#SBATCH --job-name=kam-nq-weight-dose-native
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
owner_dir() {
    [[ -d "$1" && -O "$1" && ! -L "$1" && "$(stat -c '%a' "$1")" == 700 ]]
}
owner_file() {
    [[ -f "$1" && -O "$1" && ! -L "$1" && "$(stat -c '%a' "$1")" == 600 ]]
}

[[ "$#" == 7 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 ]]
case "${SLURM_JOB_ACCOUNT:?}" in
    joel.harley|uf-dsi) ;;
    *) exit 2 ;;
esac
role=$1
seed=$2
route=$3
stage_pin=$4
wrapper_pin=$5
material_pin=$6
release_pin=$7
[[ "$seed" =~ ^7312(01|11|21)$ && "$route" =~ ^top4-(odd|silu)$ ]]
for pin in "$stage_pin" "$wrapper_pin" "$material_pin" "$release_pin"; do is_pin "$pin"; done
[[ "$stage_pin" == 8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118 ]]
[[ "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]

base=/blue/uf-dsi/$USER
stage=$base/kam_nq_nuisance_weight_dose_native_v1
development=$base/kam_nq_write_native_development_v1
training=$base/kam_nq_write_native_learning_v1
old=$base/kam_same_rank_native_generated_v1/source
physics=$base/kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233
[[ "${SLURM_SUBMIT_DIR:?}" == "$stage" ]]
args=()
case "$role" in
    engineering) ;;
    evaluation) args+=(--engineering-root "$stage/results") ;;
    *) exit 64 ;;
esac
scope=$stage/$role-worker
for directory in "$stage" "$stage/results" "$stage/logs" "$scope"; do owner_dir "$directory"; done
for file in source-release.safe.json materialization.safe.json tokens.private.json ranges.private.json targets.private.json; do
    owner_file "$scope/$file"
done
owner_file "$physics/execution.safe.json"
owner_file "$physics/issued-weights.private.pt"

cd "$stage"
printf '%s  %s\n' "$wrapper_pin" weight_dose_native.sbatch "$stage_pin" SCORE.sha256 \
    "$material_pin" "$scope/materialization.safe.json" "$release_pin" "$scope/source-release.safe.json" \
    3c99cad1317da72fee39128315188db0b161f53a7bead9110d25f1e06c481fcd "$development/DEVELOPMENT.sha256" \
    4d3c6393480686461b8f61b94012a22ab82637cdcbf9955e39f85ae9f3775e33 "$training/TRAIN.sha256" \
    cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9 "$old/DEPLOY.sha256" \
    644f9c5ee94f28d8f6ba810d17812b2352b10db1e0e1539978a584b771fcc096 "$physics/execution.safe.json" \
    e0ff94b28ef386fcd44aeed39c79026bbf4ae8b51c57c543211a4f54ca4f646d "$physics/issued-weights.private.pt" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SCORE.sha256
(cd "$development" && sha256sum --strict --quiet -c DEVELOPMENT.sha256)
(cd "$training" && sha256sum --strict --quiet -c TRAIN.sha256)
(cd "$old" && sha256sum --strict --quiet -c DEPLOY.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$stage:$development:$training:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror "$stage/fixture_weight_dose_score.py" >&2
exec python -BWerror "$stage/score_weight_dose.py" --role "$role" --seed "$seed" --route "$route" \
    --protocol "$stage/EVALUATION_PROSPECT.md" --stage-manifest "$stage/SCORE.sha256" --stage-sha256 "$stage_pin" \
    --materialization-sha256 "$material_pin" --release-sha256 "$release_pin" \
    --physics "$physics/execution.safe.json" --weights "$physics/issued-weights.private.pt" \
    --native-helper "$old/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
    --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
    --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" "${args[@]}"
