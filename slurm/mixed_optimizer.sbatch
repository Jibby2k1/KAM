#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_optimizer_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
phase="${1:?}"
case "$phase" in
    tune) seeds=(875173 875179 875183) ;;
    test) seeds=(875189 875191 875201 875207 875209) ;;
    *) exit 2 ;;
esac
arms=(K1 T1)
optimizers=(adamw radam)
index="${SLURM_ARRAY_TASK_ID:?}"
exec python -B scripts/kam_mixed_optimizer.py "$phase" "$stage" --seed "${seeds[index/4]}" --arm "${arms[(index%4)/2]}" --optimizer "${optimizers[index%2]}"
