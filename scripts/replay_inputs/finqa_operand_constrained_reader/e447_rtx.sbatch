#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-e447-finqa-constrained-value
set -euo pipefail
umask 077
root=$1
pin=4bb84fe69cd8cc3e0b5597bccff32287159ad37cdfb4f7e6599f05f9ff9f2990
preflight=38bf2484a13a89b8798f0d6ade4a87f0a69e9c5d211e13dc1f146ff3aa9362b8
model_pin=94da0b0d9549733d577ae5c32eaf89700cd6c22790233ebf45e2746280201843
ancestor=/blue/uf-dsi/rvalle1/kam_e436_finqa_operand_reader_20261202_v1
model=/data/ai/models/nlp/llama/models_llama3/Meta-Llama-3-8B-Instruct-hf
cd "$root/grammar-stage-v1"
printf '%s  E447_GRAMMAR.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E447_GRAMMAR.sha256
module load pytorch/2.8.0
shared=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
export PYTHONPATH="$shared/runtime"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B run_grammar_e447.py --mode run --stage-sha256 "$pin" --preflight-sha256 "$preflight" \
  --model-receipt "$ancestor/frozen-model.safe.json" --model-receipt-sha256 "$model_pin" \
  --tokenizer-file "$model/tokenizer.json" --tokenizer-config "$model/tokenizer_config.json" \
  --blind-input "$ancestor/blind-v1/reader.jsonl" --output "$root/outputs-v1"
