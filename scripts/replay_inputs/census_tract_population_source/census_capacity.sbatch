#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# -ge 2 && "$1" =~ ^(acquire|capacity)$ && "$2" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
phase=$1
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
source=$base/kam_census_tract_population_data_v1
results=$base/kam_census_tract_population_results_v1
cd "$stage"
printf '%s  %s\n' "$2" SOURCE.sha256 \
  8ce33f264e5be3cc82875920b72448670e186e233875f60eef57586833cacbf6 PROSPECT.md \
  13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118 SOURCE_LOCK.json | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
python -B -W error fixture_census_capacity.py >&2
case "$phase" in
  acquire)
    [[ $# == 2 ]]
    exec python -B -W error acquire_census_capacity.py --archive-dir "$source" \
      --acquisition "$results/acquisition-$SLURM_JOB_ID.private.json"
    ;;
  capacity)
    [[ $# == 4 && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^[a-f0-9]{64}$ ]]
    exec python -B -W error census_capacity.py --archive-dir "$source" \
      --acquisition "$results/acquisition-$3.private.json" --acquisition-sha256 "$4" \
      --output "$results/tract-capacity-$SLURM_JOB_ID.safe.json"
    ;;
esac
