#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
old=/blue/bala1s/$USER
gpu=$base/kam_hotpot_forward_native_development_v1
canary=$base/kam_hotpot_forward_native_canary_v1
span=$base/kam_hotpot_forward_development_spans_v1
null=$base/kam_hotpot_forward_development_null_v1
stock=$base/kam_nq_upstream_native_v1
prospect_pin=229ff22c82840689b22a8d552b53852974cc5f54ef60f933a079f71b13ef9d87
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$prospect_pin" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
for raw in 54116684 54116685 54116568; do
    sacct -X -n -P -j "$raw" -o JobIDRaw,Account,State,ExitCode |
        awk -F '|' -v raw="$raw" '$1 == raw && ($2 == "uf-dsi" || $2 == "uf-sps" || $2 == "joel.harley") && $3 == "COMPLETED" && $4 == "0:0" {n++} END {if (n != 1) exit 65}'
done

source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/fixture_project_native_profiles.py"
python -B -W error "$stage/fixture_trajectory_recurrence.py"
projection_dir="$stage/projection-$SLURM_JOB_ID"
read -r projection_pin projection_receipt < <(python -B "$stage/project_native_profiles.py" \
    --native-root "$gpu" --inputs "$old/kam_live_token_factorial_nov28_v1/inputs.json" \
    --native-canary "$canary/forward-geometry-canary-731201.safe.json" --span-dir "$span/run-1/development-spans" \
    --span-replay "$span/run-2/development-spans" --null-dir "$null/run-1/development-null" \
    --null-replay "$null/run-2/development-null" --null-calibration "$stage/development-null-calibration.safe.json" \
    --fit-authority "$stock/fit-authority.json" --prospect "$stage/PROTOCOL.md" --prospect-sha256 "$prospect_pin" \
    --out "$projection_dir")
[[ "$projection_pin" =~ ^[a-f0-9]{64}$ && "$projection_receipt" == profile-projection.safe.json ]]
exec python -B "$stage/grade_recurrence.py" --projection "$projection_dir" --projection-sha256 "$projection_pin" \
    --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$prospect_pin" --out "$stage/recurrence-$SLURM_JOB_ID.safe.json"
