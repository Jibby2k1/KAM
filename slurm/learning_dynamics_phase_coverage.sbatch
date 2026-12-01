#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=18G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_markov_phase_coverage_nov30_v1"
parent="$root/kam_learning_dynamics_phase_curriculum_nov30_v1"
audit="$root/kam_learning_dynamics_recency_nov30_v1"
baseline="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
position="$root/kam_learning_dynamics_relative_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent:$position:$audit:$baseline:$baseline/scripts:$qasper:$qasper/control:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seeds=(574081 574121 574127)
exec python -B audit_kam_markov_phase_coverage.py run "$stage" "$parent" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
