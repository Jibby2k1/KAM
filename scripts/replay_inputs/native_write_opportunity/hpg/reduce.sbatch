#!/bin/bash
set -euo pipefail
umask 077
if [[ $# != 11 ]]; then
  printf 'Usage: %s SOURCE_SHA PROTOCOL_SHA WIRE_SHA CANARY_JOB CANARY_SHA FIT0_JOB FIT0_SHA FIT1_JOB FIT1_SHA FIT2_JOB FIT2_SHA\n' "$0" >&2
  exit 64
fi
source_sha=$1
protocol_sha=$2
wire_sha=$3
canary_job=$4
canary_sha=$5
jobs=("$6" "$8" "${10}")
record_shas=("$7" "$9" "${11}")
seeds=(731201 731211 731221)
for digest in "$source_sha" "$protocol_sha" "$wire_sha" "$canary_sha" "${record_shas[@]}"; do
  [[ "$digest" =~ ^[a-f0-9]{64}$ ]]
done
for job in "$canary_job" "${jobs[@]}"; do
  [[ "$job" =~ ^[1-9][0-9]*$ ]]
done
base=/blue/uf-dsi/$USER
stage=$base/kam_twowiki_native_write_opportunity_v1
cd "$stage"
[[ $(stat -c %a .) == 700 && -O . ]]
wire="$stage/capsule/opportunity-wire.private.json"
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol_sha" PROTOCOL.md "$wire_sha" "$wire" "$canary_sha" opportunity-canary-731201.safe.json | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

accounting_row() {
  local job=$1 output=$2
  sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,AllocTRES,Account,Partition |
    awk -F '|' -v id="$job" '$1 == id {print; n++} END {if (n != 1) exit 65}' > "$output"
}

canary_accounting="$stage/canary-accounting-$SLURM_JOB_ID.safe.txt"
accounting_row "$canary_job" "$canary_accounting"
read -r canary_account_sha _ < <(sha256sum "$canary_accounting")
fit_args=()
for index in 0 1 2; do
  seed=${seeds[$index]}
  job=${jobs[$index]}
  digest=${record_shas[$index]}
  path="$stage/fit-$seed-accounting-$SLURM_JOB_ID.safe.txt"
  printf '%s  %s\n' "$digest" "opportunity-$seed/receipt.safe.json" | sha256sum --strict --quiet -c
  accounting_row "$job" "$path"
  read -r account_sha _ < <(sha256sum "$path")
  fit_args+=(--fit "$seed" "$digest" "$job" "$path" "$account_sha")
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$stage/opportunity-result-$SLURM_JOB_ID.safe.json"
python -B "$stage/reduce_opportunity.py" --stage "$stage" --fit-authority "$stage/fit-authority.json" \
  --wire "$wire" --wire-sha256 "$wire_sha" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --source-manifest-sha256 "$source_sha" --canary-job "$canary_job" --canary-sha256 "$canary_sha" \
  --canary-accounting "$canary_accounting" --canary-accounting-sha256 "$canary_account_sha" \
  "${fit_args[@]}" --out "$out"
sha256sum "$out"
