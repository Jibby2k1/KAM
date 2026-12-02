#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --array=0-6%2
#SBATCH --job-name=kam-dream-e361-reader
set -euo pipefail
umask 077

[[ $# -eq 11 ]]
stage=$(cd "$1" && pwd)
manifest=$2
shift 2
cd "$stage"
printf '%s  E361_COMPUTE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E361_COMPUTE.sha256
phase=$1
wire_sha=$2
blind=$3
results=$4
e350=$5
e346=$6
e334=$7
e314=$8
model=$9
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$e314/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B reader_e361.py --e350 "$e350" --e346 "$e346" --e334 "$e334" --e314 "$e314" --model "$model" \
    --phase "$phase" --reader-receipt-sha256 "$wire_sha" --blind "$blind" --results "$results" --slot "$SLURM_ARRAY_TASK_ID"
