#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_pooled_evidence_objective_nov30_v1"
assets="$root/kam_evidence_loss_nov28_v1"
source="$root/kam_live_token_factorial_nov28_v1"
model="$root/kam_llama3_factorial_v1"
module load pytorch/2.8.0
cd "$work"
export PYTHONPATH="$work:$assets:$root/kam_sparse_adaptation_nov28_v1:$root/kam_route_distill_nov28_v1:$root/kam_attention_transfer_nov28_v1:$root/kam_long_hotpot_transfer_nov28_v1:$root/kam_query_window_nov28_v1:$root/kam_evidence_fallback_nov28_v1:$root/kam_first_block_nov28_v1:$root/kam_backbone_shortlist_nov28_v1:$root/kam_long_sparse_nov28_v1:$source:$model:$model/runtime:$model/repo/scripts:$model/repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B kam_pooled_evidence_objective.py "$model" "$source" "$assets" "$work" "${1:?Specify training phase}" "${SLURM_ARRAY_TASK_ID:-0}"
