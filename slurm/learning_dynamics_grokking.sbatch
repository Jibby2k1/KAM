#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=18G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="${KAM_GROKKING_STAGE:?}"
parent="$root/kam_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seeds=(575101 575107 575113)
arms=(T0 T1 K1)
set -- "${SLURM_ARRAY_TASK_ID:?}"
if [[ "${KAM_GROKKING_PANEL:?}" == ordered ]]; then
    seed="${seeds[$1]}"
    arm=T0
else
    seed="${seeds[$(($1 / 3))]}"
    arm="${arms[$(($1 % 3))]}"
fi
extra=()
if [[ "${KAM_GROKKING_EAGER:-0}" == 1 ]]; then
    extra+=(--eager)
fi
exec python -B kam_modular_addition_dynamics.py run "$stage" --seed "$seed" --arm "$arm" "${extra[@]}"
