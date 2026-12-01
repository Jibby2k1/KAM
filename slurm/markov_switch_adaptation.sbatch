#!/usr/bin/env bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_markov_switch_adapt_dec01_v1"
parent="$root/kam_learning_dynamics_phase_curriculum_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
audit="$root/kam_learning_dynamics_recency_nov30_v1"
position="$root/kam_learning_dynamics_relative_nov30_v1"
baseline="$root/kam_learning_dynamics_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent:$position:$audit:$baseline:$baseline/scripts:$qasper:$qasper/control:$PYTHONPATH"
export KAM_ADAPT_TEACHER_ROOT="${KAM_ADAPT_TEACHER_ROOT:?}"
seeds=(574081 574121 574127)
exec python -B kam_markov_switch_adaptation.py "${KAM_SWITCH_ADAPT_PHASE:?}" "$stage" "$parent" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
