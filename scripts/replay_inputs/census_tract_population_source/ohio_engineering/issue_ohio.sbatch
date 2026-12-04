#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 3 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
original=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
data=$base/kam_census_tract_population_data_v1
results=$base/kam_census_ohio_role_results_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
history=$(sha256sum "$stage/ROLE_AUTHORITY.json" | cut -d' ' -f1)
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(
  cd "$original"
  printf '%s  %s\n' c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 SOURCE.sha256 | sha256sum --strict --quiet -c
  sha256sum --strict --quiet -c SOURCE.sha256
)
(
  cd "$projection"
  printf '%s  %s\n' c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb PROJECTION.sha256 | sha256sum --strict --quiet -c
  sha256sum --strict --quiet -c PROJECTION.sha256
)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$projection:$original"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -BWerror fixture_ohio_roles.py >&2
exec python -BWerror issue_ohio_engineering.py --archive-dir "$data" \
  --acquisition "$base/kam_census_tract_population_results_v1/acquisition-54242836.private.json" \
  --source-receipt "$base/kam_census_tract_population_projection_results_v2/tract-projected-capacity-54244513.safe.json" \
  --model-root "$model" --protocol "$stage/PROSPECT.md" --protocol-sha256 "$2" \
  --history "$stage/ROLE_AUTHORITY.json" --history-sha256 "$history" --stage-sha256 "$1" \
  --key "$results/authority/ohio-role.key" --key-sha256 "$3" --out "$results" --job "$SLURM_JOB_ID"
