#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=18G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_grokking_grouped_dec01_v1"
parent="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seeds=(575101 575107 575113)
exec python -B kam_modular_addition_graph_retry.py "$stage" "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
