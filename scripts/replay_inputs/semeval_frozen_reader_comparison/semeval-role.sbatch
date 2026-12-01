#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-semeval-role
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
module load pytorch/2.8.0
base="/blue/bala1s/rvalle1"
experiment="$base/kam_semeval_llama_role_dec01_v1"
model="$base/kam_llama3_factorial_v1"
loader="$base/kam_fewrel_llama_role_dec01_v1/score.py"
cd "$experiment"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$experiment:$model:$model/runtime:$model/repo/scripts:$model/repo"
python -B semeval_score.py fixture
python -B semeval_score.py score --work "$experiment" --model "$model" --loader "$loader" --backend cuda
exec python -B semeval_score.py grade --work "$experiment"
