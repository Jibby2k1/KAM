#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
stage=$SLURM_SUBMIT_DIR
[[ $# == 10 ]]
source_sha=$1
protocol_sha=$2
wire_sha=$3
owner_sha=$4
jobs=("$5" "$7" "$9")
pins=("$6" "$8" "${10}")
seeds=(731201 731211 731221)
for pin in "$source_sha" "$protocol_sha" "$wire_sha" "$owner_sha" "${pins[@]}"; do
  [[ "$pin" =~ ^[a-f0-9]{64}$ ]]
done
base=/blue/uf-dsi/$USER
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
cd "$stage"
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol_sha" PROTOCOL.md "$wire_sha" "$wire" \
  "$owner_sha" score/OWNER.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd score && sha256sum --strict --quiet -c OWNER.sha256)
args=()
for index in 0 1 2; do
  raw=${jobs[$index]}
  [[ "$raw" =~ ^[1-9][0-9]*$ ]]
  job=$(sacct -X -n -P -j "$raw" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v id="$raw" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 != "bala1s" && $5 == "hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {print; n++} END {if (n != 1) exit 65}')
  [[ -n "$job" ]]
  args+=(--fit "${seeds[$index]}" "${pins[$index]}" "$raw")
done
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$stage/score"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/score/fixture_review_stock.py"
out="$stage/owner-review-$SLURM_JOB_ID"
python -B "$stage/score/review_stock.py" --stage "$stage" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --source-manifest-sha256 "$source_sha" --wire "$wire" --wire-sha256 "$wire_sha" --fit-authority "$stage/fit-authority.json" \
  "${args[@]}" --out "$out"
sha256sum "$out/review.safe.json"
