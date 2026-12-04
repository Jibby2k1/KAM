#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 2 && "$1" =~ ^[0-9a-f]{64}$ ]]
stage_pin=$1
cpu_audit=$2
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
old=/blue/bala1s/$USER
stock=$base/kam_nq_upstream_native_v1
source_pin=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
archived_pin=9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246
cpu_pin=cc63c226ff619c072d121e84674e1fe2bd9137404e16f7dfd8fc41b63d2ccde8
original_pin=43d3c6879900846a3ee28a408c3aca12a81fbb4bab52c20ddc2db5ccc0baeee9
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$source_pin" "$stock/SOURCE.sha256" \
  "$original_pin" verify_native_restart_canary.py \
  "$archived_pin" "$stock/ARCHIVED_NATIVE.sha256" "$cpu_pin" "$cpu_audit" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$stock:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python -B "$stage/diagnose_native_restart_canary.py" --stage "$stock" --fit-authority "$stock/fit-authority.json" \
  --cpu-audit "$cpu_audit" --work "$old/kam_live_token_factorial_nov28_v1" --root "$old/kam_llama3_factorial_v1" \
  --out "$stage/restart-diagnostic-v2-$SLURM_JOB_ID.safe.json"
