#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_live_policy_swap_nov30_v1"
model="$root/kam_llama3_factorial_v1"
live="$root/kam_live_token_factorial_nov28_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
retrieval="$root/kam_guarded_shared_kv_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$wiki:$retrieval:$root/kam_shared_kv_partition_nov30_v1:$qasper:$qasper/control:$root/kam_evidence_binding_nov30_v1/scripts:$live:$PYTHONPATH"
seeds=(731201 731211 731221)
training=(soft-linear top4-linear)
modality=(wikitext musique hotpot)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B eval_kam_live_policy_swap.py run "$work" "$wiki" "$retrieval" "$model" "$live" "${seeds[i/6]}" "${training[(i/3)%2]}" "${modality[i%3]}"
