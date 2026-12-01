#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:12:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_fed_equivalence_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
fed="$root/kam_revision_fed_holdout_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$fed:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test ! -e "$stage/answer-key.json"
exec python -B eval_kam_fed_equivalence.py run "$stage" --model "$model"
