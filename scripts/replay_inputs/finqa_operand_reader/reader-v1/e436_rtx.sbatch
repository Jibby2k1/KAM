#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-e436-finqa-operand-reader
set -euo pipefail
umask 077
root=$1
pin=$2
model_pin=$3
cd "$root/stage-v1"
printf '%s  E436_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E436_STAGE.sha256
module load pytorch/2.8.0
shared=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
export PYTHONPATH="$shared/runtime"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fixture_e436.py
exec python -B run_reader_e436.py --stage-sha256 "$pin" --model-receipt-sha256 "$model_pin" \
 --input "$root/blind-v1/reader.jsonl" --model-receipt "$root/frozen-model.safe.json" --output "$root/results-v1"
