#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=17G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$qasper:$qasper/control:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
entry=scripts/kam_learning_dynamics_markov.py
if [[ "${1:?}" == smoke ]]; then
    python -B "$entry" freeze "$stage"
    exec python -B "$entry" smoke "$stage"
fi
seeds=(570351 570367 570391)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
for arm in T0 T1 K0 K1; do
    python -B "$entry" train "$stage" --arm "$arm" --seed "$seed"
done
