#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
runtime=/blue/uf-dsi/$USER
scored=$runtime/kam_twowiki_native_score_v1
panel=$runtime/kam_twowiki_native_panel_seal_v1
protocol_pin=1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$protocol_pin" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$runtime/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$scored"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/fixture_replicate_recurrence.py"
python -B -W error "$stage/fixture_project_twowiki_profiles.py" --scored-source "$scored" --roster-code "$stage/roster_projection.py"
projection="$stage/projection-$SLURM_JOB_ID"
read -r profile_pin receipt < <(python -B "$stage/project_twowiki_profiles.py" --scored "$scored" \
  --handoff "$panel/run-1" "$panel/run-2" --execution "$stage/2wiki-native-owner-execution.safe.json" \
  --calibration "$stage/2wiki-native-forward.safe.json" --roster-code "$stage/roster_projection.py" \
  --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_pin" --out "$projection")
[[ "$profile_pin" =~ ^[a-f0-9]{64}$ && "$receipt" == profile-projection.safe.json ]]
exec python -B "$stage/grade_twowiki_recurrence.py" --protocol "$stage/PROTOCOL.md" --projection "$projection" \
  --projection-sha256 "$profile_pin" --out "$stage/recurrence-$SLURM_JOB_ID.safe.json"
