#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e202-bf16-reader
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
if (( $# != 5 )); then
    printf 'Expected stage, model root, stage SHA, protocol SHA and CPU fixture SHA.\n' >&2
    exit 2
fi
stage=$1
model=$2
stage_pin=$3
protocol=$4
fixture=$5
cd "$stage"
printf '%s  %s\n' "$stage_pin" E202_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E202_STAGE.sha256 --quiet
sha256sum -c E198_STAGE.sha256 --quiet
sha256sum -c E192_STAGE.sha256 --quiet
sha256sum -c INHERITED_E186.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B run_compaction_flag.py --model-root "$model" --work "$stage/run-${SLURM_JOB_ID:?}" --protocol "$protocol" --fixture "$fixture"
