#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
scored=$base/kam_twowiki_native_score_v1
panel=$base/kam_twowiki_native_panel_seal_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$scored"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/fixture_tie_ceiling.py"
exec python -B "$stage/read_tie_ceiling.py" --scored "$scored" --handoff "$panel/run-1" "$panel/run-2" \
  --execution "$stage/2wiki-native-owner-execution.safe.json" --protocol "$stage/PROTOCOL.md" \
  --protocol-sha256 "$2" --out "$stage/tie-ceiling-$SLURM_JOB_ID.safe.json"
