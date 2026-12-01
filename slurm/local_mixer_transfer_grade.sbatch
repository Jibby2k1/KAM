#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_local_mixer_transfer_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
seeds=(731201 731211 731221)
label="${seeds[${SLURM_ARRAY_TASK_ID:?}]}-lower_lr_kl05-mlp"
for task in humaneval mbpp; do
    python -B "$model/grade_kam_general_code.py" --task "$task" --data "$model/data" --image "$model/python.sif" \
      --generation "$stage/$task-$label.json" --output "$stage/$task-$label-graded.json"
done
