#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

[[ $# -ge 4 ]]
mode=$1
pin=$2
role_job=$3
issue_pin=$4
shift 4
is_pin "$pin"
is_job "$role_job"
is_pin "$issue_pin"
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
role_stage=$base/kam_census_ohio_formats_role_v1
role_dir=$base/kam_census_ohio_formats_role_results_v1/formats-role-$role_job
results=$base/kam_census_ohio_formats_stock_results_v1
old_role_stage=$base/kam_census_ohio_role_v1
old_role=$base/kam_census_ohio_role_results_v1/ohio-role-54247733
old_stock_stage=$base/kam_census_ohio_stock_v2
old_grade=$base/kam_census_ohio_stock_results_v2/ohio-stock-grade-54249253.safe.json
projection=$base/kam_census_tract_population_projection_v2
source=$base/kam_census_tract_population_source_v1
stock_helper=$old_stock_stage/census_ohio_stock.py
stock_pin=73c0de3b7d21f8cfe21331e8fd17698f70a10d68888c199bdf15fb436b6df3b4
native_helper=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
native_pin=5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
protocol=b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b
role_pin=675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
cd "$stage"
printf '%s  %s\n' "$pin" SOURCE.sha256 "$issue_pin" "$role_dir/issuance.safe.json" \
  "$role_pin" "$role_stage/SOURCE.sha256" \
  "$protocol" "$role_stage/NUMERICAL_RESPONSE_PROSPECT.md" \
  "$stock_pin" "$stock_helper" "$native_pin" "$native_helper" \
  dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d "$old_role_stage/SOURCE.sha256" \
  86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf "$old_stock_stage/SOURCE.sha256" \
  c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 "$source/SOURCE.sha256" \
  c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb "$projection/PROJECTION.sha256" | sha256sum --strict --quiet -c
for root in "$stage" "$role_stage" "$old_role_stage" "$old_stock_stage" "$source"; do
    (cd "$root" && sha256sum --strict --quiet -c SOURCE.sha256)
done
(cd "$projection" && sha256sum --strict --quiet -c PROJECTION.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$role_stage:$old_role_stage:$old_stock_stage:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

case "$mode" in
  stock)
    [[ $# == 1 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
    is_pin "$1"
    python -BWerror fixture_response_stock.py --stock-helper "$stock_helper" --native-helper "$native_helper" \
      --protocol "$role_stage/NUMERICAL_RESPONSE_PROSPECT.md" >&2
    exec python -B response_stock.py --wire "$role_dir/worker/wire.private.json" --wire-sha256 "$1" \
      --issuance "$role_dir/issuance.safe.json" --issuance-sha256 "$issue_pin" \
      --protocol "$role_stage/NUMERICAL_RESPONSE_PROSPECT.md" --protocol-sha256 "$protocol" \
      --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$pin" \
      --stock-helper "$stock_helper" --native-helper "$native_helper" --model-root "$model" \
      --output-dir "$results/response-stock-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    is_job "$1"
    is_pin "$2"
    sacct -X -n -P -j "$1" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F '|' -v job="$1" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" && $5=="hpg-rtx6000" &&
        $6 ~ /(^|,)gres\/gpu=1(,|$)/ { n++ } END { exit(n != 1) }'
    python -BWerror fixture_reduce_numerical_formats.py >&2
    python -BWerror fixture_grade_numerical_formats.py --protocol "$role_stage/NUMERICAL_RESPONSE_PROSPECT.md" >&2
    exec python -B grade_numerical_formats.py --role-dir "$role_dir" --issuance-sha256 "$issue_pin" \
      --stock-dir "$results/response-stock-$1" --worker-receipt-sha256 "$2" --job "$1" \
      --role-stage-manifest "$role_stage/SOURCE.sha256" --role-stage-sha256 "$role_pin" \
      --worker-stage-manifest "$stage/SOURCE.sha256" --worker-stage-sha256 "$pin" \
      --native-helper-sha256 "$native_pin" --protocol "$role_stage/NUMERICAL_RESPONSE_PROSPECT.md" \
      --protocol-sha256 "$protocol" --model-root "$model" --old-issuance "$old_role/issuance.safe.json" \
      --old-grade "$old_grade" --old-orientation "$old_role/owner/orientation.private.json" \
      --out "$results/response-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac
