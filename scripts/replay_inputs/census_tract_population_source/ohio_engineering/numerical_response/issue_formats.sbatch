#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 3 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
role=$base/kam_census_ohio_role_v1
old=$base/kam_census_ohio_role_results_v1/ohio-role-54247733
grade=$base/kam_census_ohio_stock_results_v2/ohio-stock-grade-54249253.safe.json
results=$base/kam_census_ohio_formats_role_results_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" NUMERICAL_RESPONSE_PROSPECT.md \
  dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d "$role/SOURCE.sha256" \
  c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 "$source/SOURCE.sha256" \
  c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb "$projection/PROJECTION.sha256" | sha256sum --strict --quiet -c
for root in "$stage" "$source" "$role"; do
    (cd "$root" && sha256sum --strict --quiet -c SOURCE.sha256)
done
(cd "$projection" && sha256sum --strict --quiet -c PROJECTION.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$role:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -BWerror fixture_numerical_formats.py --model-root "$model" >&2
exec python -BWerror issue_formats.py --archive-dir "$base/kam_census_tract_population_data_v1" \
  --acquisition "$base/kam_census_tract_population_results_v1/acquisition-54242836.private.json" \
  --source-receipt "$base/kam_census_tract_population_projection_results_v2/tract-projected-capacity-54244513.safe.json" \
  --model-root "$model" --protocol "$stage/NUMERICAL_RESPONSE_PROSPECT.md" --protocol-sha256 "$2" \
  --stage-sha256 "$1" --key "$results/authority/formats.key" --key-sha256 "$3" --out "$results" \
  --job "$SLURM_JOB_ID" --previous-issuance "$old/issuance.safe.json" --previous-grade "$grade" \
  --previous-owner "$old/owner/orientation.private.json"
