#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 2 && "$1" =~ ^(tiny|registered)$ && "$2" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
mode=$1
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
native=$base/kam_nq_upstream_native_v1
cd "$stage"
printf '%s  %s\n' "$2" SOURCE.sha256 c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8 "$native/SOURCE.sha256" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 "$native/ARCHIVED_NATIVE.sha256" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$native" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$native/archived-native/scripts:$native/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$mode" in
  tiny) exec python -B fixture_frozen_suffix.py --transformers-fixture --device cuda --widths 96 2048 ;;
  registered) exec python -B fixture_frozen_suffix.py --device cuda --widths 2048 8192 \
    --registered-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" ;;
esac
