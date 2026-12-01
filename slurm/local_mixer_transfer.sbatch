#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_local_mixer_transfer_dec01_v1"
owner="$root/kam_llama_local_mixer_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
govreport="$root/kam_govreport_ppl_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$owner:$wiki:$govreport:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
arms=(mlp local-dot)
mode="${KAM_MIXER_TRANSFER_MODE:?}"
index="${SLURM_ARRAY_TASK_ID:?}"
if [[ "$mode" == classic ]]; then
    exec python -B eval_kam_local_mixer_transfer.py classic "$stage" --mixer "$owner" --original "$model" --seed "${seeds[$index]}"
fi
if [[ "$mode" == wiki ]]; then
    corpus="$wiki"
else
    [[ "$mode" == govreport ]]
    corpus="$govreport"
fi
exec python -B eval_kam_local_mixer_transfer.py corpus "$stage" --mixer "$owner" --original "$model" --reference "$corpus" \
  --seed "${seeds[$((index / 2))]}" --arm "${arms[$((index % 2))]}" --corpus "$mode"
