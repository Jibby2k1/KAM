#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_modular_coverage_dec01_v1"
parent="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -B kam_modular_addition_coverage.py run "$stage" --index "${SLURM_ARRAY_TASK_ID:?}"
