#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
base=/blue/uf-dsi/$USER
original=$base/kam_census_tract_population_source_v1
source=$base/kam_census_tract_population_data_v1
original_results=$base/kam_census_tract_population_results_v1
results=$base/kam_census_tract_population_projection_results_v2
cd "$SLURM_SUBMIT_DIR"
printf '%s  %s\n' "$1" PROJECTION.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c PROJECTION.sha256
(
  cd "$original"
  printf '%s  %s\n' c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 SOURCE.sha256 | sha256sum --strict --quiet -c
  sha256sum --strict --quiet -c SOURCE.sha256
)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$original"
python -B -W error fixture_census_projected_capacity.py >&2
exec python -B -W error census_projected_capacity.py --archive-dir "$source" \
  --acquisition "$original_results/acquisition-54242836.private.json" \
  --acquisition-sha256 91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689 \
  --output "$results/tract-projected-capacity-$SLURM_JOB_ID.safe.json"
