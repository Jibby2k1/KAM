#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_longbench_qmsum_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
nq="$KAM_HPG_ROOT/kam_nq_native_wide_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
case ${1:-} in
freeze)
    exec python -B eval_kam_longbench_qmsum.py freeze "$work" "$model" "$nq/qasper-choice.json"
    ;;
pilot)
    exec python -B eval_kam_longbench_qmsum.py run "$work" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" --seed 731201 --shard 0 --pilot
    ;;
test)
    seeds=(731201 731211 731221)
    i=${SLURM_ARRAY_TASK_ID:?}
    if (( i < 30 )); then
        seed=(--seed "${seeds[i/10]}")
    else
        seed=()
    fi
    exec python -B eval_kam_longbench_qmsum.py run "$work" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" "${seed[@]}" --shard "$((i%10))"
    ;;
*)
    exit 2
    ;;
esac
