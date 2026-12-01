#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=25G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mlp_hellaswag_dec01_v1"
owner="$root/kam_llama_local_mixer_nov30_v1"
portable="$root/kam_adapter_portable_latency_dec01_v1"
hella="$root/kam_hellaswag_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$owner:$portable:$hella:$root/kam_wikitext103_full_nov30_v1:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
exec python -B eval_kam_mlp_hellaswag.py run "$stage" --original "$model" --owner "$owner" \
  --baselines "$hella" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
