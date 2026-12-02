#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e220-knownness
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
if (( $# != 10 && $# != 12 )); then
  printf 'Expected stage role selector model work-parent source wire source-sha fixture-sha stage-sha [decision decision-sha].\n' >&2
  exit 2
fi
stage=$1; role=$2; selection=$3; model=$4; work=$5; source=$6; wire=$7; source_sha=$8; fixture_sha=$9; stage_sha=${10}
if [[ "$selection" == 'array' ]]; then
  selection=${SLURM_ARRAY_TASK_ID:?}
fi
case "$role" in
  calibration) (( $# == 10 )) ;;
  held) (( $# == 12 )) ;;
  *) exit 2 ;;
esac
cd "$stage"
printf '%s  %s\n' "$stage_sha" E220_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E220_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
argv=(--role "$role" --arm "$selection" --model-root "$model" --source "$source" --source-sha "$source_sha" --wire "$wire" --fixture-sha "$fixture_sha" --work "$work/run-${SLURM_JOB_ID:?}-${selection}")
if [[ "$role" == 'held' ]]; then
  argv+=(--decision "${11}" --decision-sha "${12}")
fi
exec python -B reader_e220.py "${argv[@]}"
