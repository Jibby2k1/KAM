#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-e226-gap-serve
set -euo pipefail
umask 077
stage=${1:?E226 stage}
e209=${2:?existing E209 remote root}
model=${3:?model root}
work=${4:?output parent}
manifest=${5:?E226 manifest}
assignment_pin=${6:?opaque assignment pin}
assignment=${SLURM_ARRAY_TASK_ID:?checkpoint array ID}
cd "$stage"
printf '%s  %s\n' "$manifest" E226_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E226_STAGE.sha256 --quiet
(cd "$e209/source" && sha256sum -c E209_READER_STAGE.sha256 --quiet && sha256sum -c E191_READER_INPUTS.sha256 --quiet)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$e209/source:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B serve_e226.py --checkpoint "$assignment" --source "$e209/held-input/role-source-receipt.json" \
  --wire "$e209/held-input/reader-private/wire.json" --assignments "$stage/opaque-assignment.json" \
  --assignment-sha "$assignment_pin" --model-root "$model" --output "$work/run-${SLURM_JOB_ID:?}-$assignment" \
  --offset-file "$e209/offset-fit-after-calibration-seal-v1/offsets.json" \
  --offset-pin 81da5ab8580635826eb2fc5589fff0b59d5867f40eadd2c345cf9d934ff0705d \
  --dev-decision "$e209/calibration-grade-after-offset-seal-v1/decision.json" \
  --dev-pin a17ad4f8fd0f5117f905d080406dd9cbace8687a9724121b9b346f8ae2821ac8
