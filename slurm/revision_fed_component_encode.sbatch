#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:12:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_revision_fed_components_dec01_v1"
history="$root/kam_revision_fed_history_dec01_v1"
heads="$root/kam_revision_memory_heads_dec01_v1"
encoded="$root/kam_revision_encoder_dec01_v1"
fed="$root/kam_revision_fed_holdout_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$fed:$heads:$encoded:$history:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B analyze_kam_fed_revision_components.py encode "$stage" --previous "$fed" --encoder "$encoded" --model "$model"
