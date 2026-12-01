#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=25G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_linear_rank_truncation_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
rank="$root/kam_llama_local_rank_dec01_v1"
mixer_owner="$root/kam_llama_local_mixer_nov30_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
readers="$root/kam_llama_support_layers_nov30_v1"
holdout="$root/kam_fixed_support_ablation_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$rank:$mixer_owner:$wiki:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
exec python -B audit_kam_linear_rank_truncation.py run "$stage" --rank "$rank" --original "$model" \
  --readers "$readers" --holdout "$holdout" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
