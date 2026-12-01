#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_revision_memory_writes_unmasked_dec01_v1"
heads="$root/kam_revision_memory_heads_dec01_v1"
encoded="$root/kam_revision_encoder_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$heads:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(721311 721321 721397)
exec python -B benchmark_kam_revision_memory_writes.py "$stage" "$heads/split" "$encoded" "$heads" --seed "${seeds[SLURM_ARRAY_TASK_ID]}" --unmasked
