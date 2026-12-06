#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE_AND_CODE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(942661 942673 942707)
regimes=(free preserve)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B strong_gate.py "${2:?}" features run "${regimes[i/3]}" "${seeds[i%3]}"
