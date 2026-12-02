#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e252-openbookqa
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
role=$2
model=$3
parent=$4
wire=$5
receipt=$6
pin=$7
stage_sha=$8
lock_sha=$9
shift 9
slot=${SLURM_ARRAY_TASK_ID:-0}
[[ "$role" == development && "$slot" == 0 && "$#" == 0 || "$role" == held && "$#" == 2 ]]
cd "$stage"
printf '%s  E252_READER_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E252_READER_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
args=(--role "$role" --checkpoint "$slot" --model-root "$model" --out "$parent/run-$SLURM_JOB_ID-$slot"
      --wire "$wire" --role-receipt "$receipt" --role-sha256 "$pin" --lock-sha256 "$lock_sha")
if [[ "$role" == held ]]; then
    args+=(--dev-decision "$1" --dev-sha256 "$2")
fi
exec python -B serve_e252.py "${args[@]}"
