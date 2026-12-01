#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=17G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_learning_dynamics_support_nov30_v1"
previous="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$previous:$previous/scripts:$qasper:$qasper/control:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seeds=(570351 570367 570391)
exec python -B audit_kam_markov_support_dynamics.py evaluate "$stage" "$previous" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
