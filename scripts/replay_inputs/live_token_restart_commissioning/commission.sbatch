#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
training=/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python -B -W error "$stage/fixture_verify_live_token_restart.py"
output="$stage/admission-$SLURM_JOB_ID"
mkdir -m 700 "$output"
exec python -B "$stage/verify_live_token_restart.py" --work "$training" --fit-authority "$stage/fit-authority.json" \
  --out "$output/restart-admission.safe.json"
