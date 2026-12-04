#!/bin/bash
#SBATCH --job-name=kam-nq-native-development
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
private_dir() {
    [[ -d "$1" && -O "$1" && ! -L "$1" && "$(stat -c '%a' "$1")" =~ ^2?700$ ]]
}
cpu_phase() {
    [[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
}
gpu_phase() {
    [[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" =~ ^(joel\.harley|uf-dsi)$ ]]
}
data_directory() {
    [[ "$(dirname "$1")" == "$base/kam_nq_write_learning_materialization_cpu_v1/results" &&
       "$1" =~ /materialized-[1-9][0-9]*$ ]]
    private_dir "$1"
}
seal_file() {
    [[ "$(dirname "$1")" == "$results" && "$1" =~ /seal-[1-9][0-9]*\.safe\.json$ ]]
}
is_complete_cpu() {
    local job=$1
    sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F '|' -v id="$job" '
        $1==id && $2=="COMPLETED" && $3=="0:0" && $4=="uf-dsi" &&
        $5=="hpg-default" && $6 !~ /gres\/gpu/ { count++ } END { exit(count != 1) }'
}

[[ $# -ge 2 ]]
phase=$1
stage_pin=$2
shift 2
is_pin "$stage_pin"
is_job "${SLURM_JOB_ID:?}"
base="/blue/uf-dsi/$USER"
stage=$SLURM_SUBMIT_DIR
[[ "$stage" == "$base/kam_nq_write_native_development_v1" ]]
fit_stage="$base/kam_nq_write_native_learning_v1"
fit_results="$base/kam_nq_write_native_learning_results_v1"
results="$base/kam_nq_write_native_development_results_v1"
old="$base/kam_same_rank_native_generated_v1/source"
for directory in "$stage" "$fit_stage" "$fit_results" "$results" "$old"; do private_dir "$directory"; done
cd "$stage"
fit_stage_sha=4d3c6393480686461b8f61b94012a22ab82637cdcbf9955e39f85ae9f3775e33
printf '%s  %s\n' "$stage_pin" DEVELOPMENT.sha256 "$fit_stage_sha" "$fit_stage/TRAIN.sha256" \
  cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9 "$old/DEPLOY.sha256" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c DEVELOPMENT.sha256
(cd "$fit_stage" && sha256sum --strict --quiet -c TRAIN.sha256)
(cd "$old" && sha256sum --strict --quiet -c DEPLOY.sha256)
development_sha=$(sha256sum DEVELOPMENT_PROTOCOL.md | cut -d' ' -f1)
fit_sha=$(sha256sum "$fit_stage/TRAINING_PROTOCOL.md" | cut -d' ' -f1)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$stage:$fit_stage:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror fixture_grade_development.py >&2
python -BWerror fixture_development_execution.py >&2

case "$phase" in
  seal)
    [[ $# == 4 ]]
    cpu_phase
    data_directory "$1"
    is_pin "$2" && is_pin "$4"
    exec python -BWerror development_seal.py --materialization "$1/materialization.safe.json" --materialization-sha256 "$2" \
      --registry "$3" --registry-sha256 "$4" --training-protocol "$fit_stage/TRAINING_PROTOCOL.md" --training-sha256 "$fit_sha" \
      --development-protocol "$stage/DEVELOPMENT_PROTOCOL.md" --development-sha256 "$development_sha" \
      --fit-root "$fit_results" --out "$results/seal-$SLURM_JOB_ID.safe.json"
    ;;
  score)
    [[ $# == 6 ]]
    gpu_phase
    data_directory "$1"
    seal_file "$2"
    is_pin "$3" && is_job "$4" && is_complete_cpu "$4"
    [[ "$2" == "$results/seal-$4.safe.json" ]]
    [[ "$5" =~ ^7312(01|11|21)$ && "$6" =~ ^top4-(odd|silu)$ ]]
    exec python -BWerror development_score.py --wire "$1/development/worker/tokens.private.json" \
      --orientation "$1/development/owner/orientation.private.json" --training-seal "$2" --training-seal-sha256 "$3" \
      --seed "$5" --route "$6" --development-protocol "$stage/DEVELOPMENT_PROTOCOL.md" --development-sha256 "$development_sha" \
      --fit-root "$fit_results" --native-helper "$old/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
      --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
      --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
      --out "$results/score-$5-$6-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 4 ]]
    cpu_phase
    seal_file "$1"
    is_pin "$2" && is_pin "$4"
    exec python -BWerror development_grade.py --training-seal "$1" --training-seal-sha256 "$2" --registry "$3" \
      --registry-sha256 "$4" --score-root "$results" --out "$results/development-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac
