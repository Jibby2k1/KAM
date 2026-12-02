#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e233-wino
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
stage=$1
role=$2
model=$3
out=$4
wire=$5
source=$6
pin=$7
shift 7
index=${SLURM_ARRAY_TASK_ID:-0}
[[ "$role" == calibration && "$index" == 0 && "$#" == 0 || "$role" == held && "$#" == 2 ]]
cd "$stage"
sha256sum -c E233_STAGE.sha256 --quiet
sha256sum -c E233_PROTOCOL_PRECAL.sha256 --quiet
sha256sum -c E191_READER_INPUTS.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
args=(--role "$role" --checkpoint "$index" --model-root "$model" --output "$out/run-$SLURM_JOB_ID-$index" --wire "$wire" --source "$source" --source-pin "$pin")
if [[ "$role" == held ]]; then
  args+=(--calibration-file "$1" --calibration-pin "$2")
fi
exec python -B serve_e233.py "${args[@]}"
