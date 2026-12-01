#!/usr/bin/env bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_linear_standard_dec01_v1"
original="$root/kam_linear_full_corpora_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
owner="$root/kam_llama_local_rank_dec01_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
mixer_owner="$root/kam_llama_local_mixer_nov30_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$original:$owner:$transfer:$mixer_owner:$wiki:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
case "${KAM_LINEAR_STANDARD_MODE:?}" in
    run)
        exec python -B eval_kam_linear_standard.py run "$stage" --owner "$owner" --model "$model" --seed "$seed"
        ;;
    grade)
        for task in humaneval mbpp; do
            file="$stage/$task-$seed-lower_lr_kl05-linear"
            python -B grade_kam_general_code.py --task "$task" --data "$model/data" --image "$model/python.sif" \
                --generation "$file.json" --output "$file-graded.json"
        done
        ;;
    *) exit 3 ;;
esac
