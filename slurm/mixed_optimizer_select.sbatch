#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_optimizer_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -B scripts/kam_mixed_optimizer.py select "$stage"
