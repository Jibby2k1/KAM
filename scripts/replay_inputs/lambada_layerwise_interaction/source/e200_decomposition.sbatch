#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e200-lambada-logits
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
if (( $# != 7 )); then
    printf '%s\n' 'Expected source stage, model root, blind E190 inference wire, existing output parent, protocol SHA, fixture SHA, and lock SHA.' >&2
    exit 2
fi
stage=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
held=$3
work=$(cd "$4" && pwd)
cd "$stage"
sha256sum -c E200_STAGE.sha256 --quiet
sha256sum -c E190_STAGE.sha256 --quiet
sha256sum -c INHERITED_E180.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B run_decomposition.py --model-root "$model" --work "$work/run-${SLURM_JOB_ID:?}" --held "$held" \
  --protocol "$5" --fixture "$6" --lock "$7"
