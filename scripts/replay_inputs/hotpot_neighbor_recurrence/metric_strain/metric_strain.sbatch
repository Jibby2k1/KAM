#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
recurrence=$base/kam_hotpot_neighbor_recurrence_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/fixture_metric_strain.py" --archived-stage "$recurrence"
exec python -B "$stage/grade_metric_strain.py" --projection "$recurrence/projection-54144643" \
  --recurrence "$stage/recurrence.safe.json" --protocol "$stage/PROSPECT.md" \
  --out "$stage/metric-strain-$SLURM_JOB_ID.safe.json"
