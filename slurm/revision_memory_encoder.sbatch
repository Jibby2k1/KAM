#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_revision_encoder_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$transfer:$qasper:$qasper/control:$PYTHONPATH"
exec python -B encode_kam_revision_memory_archive.py run "$stage" --model "$model" --batch 96
