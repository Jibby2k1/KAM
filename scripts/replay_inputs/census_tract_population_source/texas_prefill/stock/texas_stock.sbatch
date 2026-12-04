#!/bin/bash
#SBATCH --job-name=texas-conditioned-stock
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

[[ $# -ge 5 ]]
mode=$1
stage_pin=$2
role_job=$3
role_pin=$4
wire_pin=$5
shift 5
is_pin "$stage_pin" && is_pin "$role_pin" && is_pin "$wire_pin" && is_job "$role_job"
is_job "${SLURM_JOB_ID:?}"
base="/blue/uf-dsi/$USER"
stage=$SLURM_SUBMIT_DIR
[[ "$stage" == "$base/kam_census_texas_prefill_stock_v1" && -O "$stage" && ! -L "$stage" ]]
role="$base/kam_census_texas_prefill_source_v1.49XV0Vzb"
role_output="$role/results/texas-prefill-role-$role_job"
results="$base/kam_census_texas_prefill_stock_results_v1"
ohl="$base/kam_census_ohio_role_v1"
old_role="$base/kam_census_ohio_formats_role_v1"
old_stock="$base/kam_census_ohio_stock_v2"
formats="$base/kam_census_ohio_formats_stock_v2"
projection="$base/kam_census_tract_population_projection_v2"
source="$base/kam_census_tract_population_source_v1"
stock_helper="$old_stock/census_ohio_stock.py"
native_helper="$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py"
model="/blue/bala1s/$USER/kam_llama3_factorial_v1"
role_stage_pin=46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf
prospect_pin=39d1ec5b640d399251a278b2931db920c52e98d76cb4f84c601af690711a2779
history_pin=33ca172f550f063b48b3377db32b6bb0e42b1ea9e5451b29857ce2fdae47720e
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$role_stage_pin" "$role/SOURCE.sha256" \
  "$prospect_pin" "$role/PROSPECT.md" "$history_pin" "$role/HISTORY_AUTHORITY.json" \
  "$role_pin" "$role_output/issuance.safe.json" \
  93ab562900d02e46354ee61106bf6271e9211d610754c01c106226aaa2996b31 "$formats/SOURCE.sha256" \
  86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf "$old_stock/SOURCE.sha256" \
  675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001 "$old_role/SOURCE.sha256" \
  dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d "$ohl/SOURCE.sha256" \
  c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 "$source/SOURCE.sha256" \
  c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb "$projection/PROJECTION.sha256" \
  73c0de3b7d21f8cfe21331e8fd17698f70a10d68888c199bdf15fb436b6df3b4 "$stock_helper" \
  5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4 "$native_helper" \
  | sha256sum --strict --quiet -c
for root in "$stage" "$role" "$formats" "$old_stock" "$old_role" "$ohl" "$source"; do
    (cd "$root" && sha256sum --strict --quiet -c SOURCE.sha256)
done
(cd "$projection" && sha256sum --strict --quiet -c PROJECTION.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$formats:$old_stock:$old_role:$ohl:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

common=(--wire "$role_output/worker/wire.private.json" --wire-sha256 "$wire_pin"
  --issuance "$role_output/issuance.safe.json" --issuance-sha256 "$role_pin"
  --role-job "$role_job" --protocol "$role/PROSPECT.md" --protocol-sha256 "$prospect_pin"
  --history-authority-sha256 "$history_pin"
  --role-stage-manifest "$role/SOURCE.sha256" --role-stage-sha256 "$role_stage_pin"
  --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$stage_pin"
  --stock-helper "$stock_helper" --native-helper "$native_helper")

case "$mode" in
  score)
    [[ $# == 0 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
    python -BWerror fixture_texas_stock.py --stock-helper "$stock_helper" --native-helper "$native_helper" >&2
    exec python -B score_texas.py "${common[@]}" --model-root "$model" --output-dir "$results/score-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    is_job "$1" && is_pin "$2"
    sacct -X -n -P -j "$1" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F '|' -v job="$1" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" && $5=="hpg-rtx6000" &&
        $6 ~ /(^|,)gres\/gpu=1(,|$)/ { n++ } END { exit(n != 1) }'
    python -BWerror fixture_texas_stock.py --stock-helper "$stock_helper" --native-helper "$native_helper" >&2
    exec python -B grade_texas.py "${common[@]}" --worker-receipt-sha256 "$2" --score-job "$1" \
      --orientation "$role_output/owner/orientation.private.json" --worker-output "$results/score-$1" \
      --out "$results/texas-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac
