#!/bin/bash
#SBATCH --job-name=kam-nq-native-roles
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

[[ $# -ge 7 ]]
phase=$1
stage_pin=$2
data_dir=$3
material_pin=$4
role_pin=$5
seed=$6
route=$7
shift 7
is_pin "$stage_pin" && is_pin "$material_pin" && is_pin "$role_pin"
[[ "$seed" =~ ^7312(01|11|21)$ && "$route" =~ ^top4-(odd|silu)$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" =~ ^(joel\.harley|uf-dsi)$ ]]
is_job "${SLURM_JOB_ID:?}"
base="/blue/uf-dsi/$USER"
stage=$SLURM_SUBMIT_DIR
old="$base/kam_same_rank_native_generated_v1/source"
results="$base/kam_nq_write_native_learning_results_v1"
[[ "$stage" == "$base/kam_nq_write_native_learning_v1" ]]
[[ "$(dirname "$data_dir")" == "$base/kam_nq_write_learning_materialization_cpu_v1/results" &&
   "$data_dir" =~ /materialized-[1-9][0-9]*$ ]]
for directory in "$stage" "$data_dir" "$results"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c '%a' "$directory")" =~ ^2?700$ ]]
done
cd "$stage"
printf '%s  %s\n' "$stage_pin" TRAIN.sha256 "$material_pin" "$data_dir/materialization.safe.json" \
  cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9 "$old/DEPLOY.sha256" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c TRAIN.sha256
(cd "$old" && sha256sum --strict --quiet -c DEPLOY.sha256)
protocol_pin=$(sha256sum TRAINING_PROTOCOL.md | cut -d' ' -f1)
extra=()
case "$phase" in
  basis)
    [[ $# == 0 ]]
    role=basis
    out="$results/basis-$seed-$route-$SLURM_JOB_ID"
    ;;
  fit)
    [[ $# == 3 && "$1" =~ ^(parent|paired|marginal|shuffled)$ ]]
    is_job "$2" && is_pin "$3"
    basis="$results/basis-$seed-$route-$2/execution.safe.json"
    printf '%s  %s\n' "$3" "$basis" | sha256sum --strict --quiet -c
    sacct -X -n -P -j "$2" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F '|' -v job="$2" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && ($4=="joel.harley" || $4=="uf-dsi") &&
        $5=="hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ { n++ } END { exit(n != 1) }'
    role=optimizer
    out="$results/fit-$seed-$route-$1-$SLURM_JOB_ID"
    extra=(--candidate "$1" --basis-receipt "$basis" --basis-receipt-sha256 "$3")
    ;;
  *) exit 64 ;;
esac
role_file="$data_dir/$role/tokens.private.json"
printf '%s  %s\n' "$role_pin" "$role_file" | sha256sum --strict --quiet -c

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$stage:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror fixture_native_learning.py >&2
exec python -BWerror native_learning.py \
  --phase "$phase" --seed "$seed" --route "$route" "${extra[@]}" \
  --native-helper "$old/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
  --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
  --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
  --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
  --role-file "$role_file" --role-sha256 "$role_pin" \
  --materialization "$data_dir/materialization.safe.json" --materialization-sha256 "$material_pin" \
  --protocol "$stage/TRAINING_PROTOCOL.md" --protocol-sha256 "$protocol_pin" --out "$out"
