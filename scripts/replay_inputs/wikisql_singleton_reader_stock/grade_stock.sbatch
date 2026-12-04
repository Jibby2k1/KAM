#!/bin/bash
#SBATCH --job-name=wikisql-stock-grade
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 17 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ ]]
stage_pin=$1
role_pin=$2
shift 2
[[ "$SLURM_JOB_PARTITION" == hpg-default && "$SLURM_JOB_ACCOUNT" != bala1s && -z "${SLURM_JOB_GPUS:-}" ]]

base=/blue/uf-dsi/$USER
stage=$SLURM_SUBMIT_DIR
source=$base/kam_wikisql_singleton_reader_stock_blind_v1
result=$base/kam_wikisql_singleton_reader_stock_results_v1
owner=$base/kam_wikisql_singleton_reader_stock_grading_v1
key=$owner/owner-key.private.json
[[ "$stage" == "$base/kam_wikisql_singleton_reader_stock_stage_v1" && -O "$key" && ! -L "$key" ]]
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$role_pin" "$source/role.safe.json" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
states=()
while [[ $# -gt 0 ]]; do
  [[ "$1" =~ ^[012]$ && "$2" =~ ^[1-9][0-9]*$ && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^[a-f0-9]{64}$ && "$5" =~ ^[a-f0-9]{64}$ ]]
  sacct -X -n -P -j "$3_$1" -o JobIDRaw,JobID,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v raw="$2" -v task="$3_$1" '
      $1==raw && $2==task && $3=="COMPLETED" && $4=="0:0" && $5!="" && $5!="bala1s" &&
      $6=="hpg-rtx6000" && $7 ~ /(^|,)gres\/gpu=1(,|$)/ {n++} END {exit(n!=1)}'
  states+=(--state "$1" "$2" "$3" "$4" "$5")
  shift 5
done
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B "$stage/run_stock_grade.py" --protocol "$stage/PROTOCOL.md" --blind-source "$source" \
    --worker-output "$result" --owner-key "$key" --output "$owner/engineering-$SLURM_JOB_ID.safe.json" \
    --role-sha256 "$role_pin" --stage-sha256 "$stage_pin" --grade-job-id "$SLURM_JOB_ID" "${states[@]}"
