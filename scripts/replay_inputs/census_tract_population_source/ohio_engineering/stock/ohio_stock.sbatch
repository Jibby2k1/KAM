#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

[[ $# -ge 4 ]]
mode=$1
pin=$2
source_job=$3
issue_pin=$4
shift 4
is_pin "$pin"
is_job "$source_job"
is_pin "$issue_pin"
base=/blue/uf-dsi/$USER
stage=$SLURM_SUBMIT_DIR
role_stage=$base/kam_census_ohio_role_v1
role=$base/kam_census_ohio_role_results_v1/ohio-role-$source_job
results=$base/kam_census_ohio_stock_results_v2
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
helper=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
helper_pin=5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4
protocol=0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a
cd "$stage"
printf '%s  %s\n' "$pin" SOURCE.sha256 "$issue_pin" "$role/issuance.safe.json" \
  "$protocol" "$role_stage/PROSPECT.md" "$helper_pin" "$helper" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(
  cd "$role_stage"
  printf '%s  %s\n' dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d SOURCE.sha256 | sha256sum --strict --quiet -c
  sha256sum --strict --quiet -c SOURCE.sha256
)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$role_stage"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$mode" in
  stock)
    [[ $# == 1 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
    is_pin "$1"
    python -BWerror fixture_census_ohio_stock.py --native-helper "$helper" --protocol "$role_stage/PROSPECT.md" >&2
    exec python -B census_ohio_stock.py --wire "$role/worker/wire.private.json" --wire-sha256 "$1" \
      --issuance "$role/issuance.safe.json" --issuance-sha256 "$issue_pin" \
      --protocol "$role_stage/PROSPECT.md" --protocol-sha256 "$protocol" \
      --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$pin" \
      --native-helper "$helper" --model-root "$model" --output-dir "$results/stock-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    is_job "$1"
    is_pin "$2"
    sacct -X -n -P -j "$1" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F '|' -v job="$1" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" && $5=="hpg-rtx6000" &&
        $6 ~ /(^|,)gres\/gpu=1(,|$)/ { n++ } END { exit(n != 1) }'
    python -BWerror fixture_grade_ohio_stock.py >&2
    exec python -B grade_ohio_stock.py --role-dir "$role" --issuance-sha256 "$issue_pin" \
      --stock-dir "$results/stock-$1" --worker-receipt-sha256 "$2" \
      --worker-stage-sha256 "$pin" --job "$1" \
      --role-protocol-sha256 "$protocol" --stock-protocol-sha256 "$protocol" \
      --native-helper-sha256 "$helper_pin" --out "$results/ohio-stock-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac
