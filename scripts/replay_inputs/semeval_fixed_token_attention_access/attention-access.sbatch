#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --job-name=kam-semeval-access-v2
#SBATCH --chdir=/blue/bala1s/rvalle1/kam_semeval_attention_access_dec01_v2
#SBATCH --output=slurm-%j.out
set -euo pipefail
umask 077
module load pytorch/2.8.0
base=/blue/bala1s/rvalle1
current="$base/kam_semeval_attention_access_dec01_v2"
previous="$base/kam_semeval_llama_role_dec01_v1"
model="$base/kam_llama3_factorial_v1"
loader="$base/kam_fewrel_llama_role_dec01_v1/score.py"
cd "$current"
sha256sum -c SHA256SUMS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$current:$model:$model/runtime:$model/repo/scripts:$model/repo"
work="$current/run-${SLURM_JOB_ID:?}"
mkdir -m 700 "$work"
python -B attention_access.py fixture --work "$work"
python -B attention_access.py score --root "$previous" --work "$work" --model "$model" --loader "$loader"
exec python -B attention_access.py grade --root "$previous" --work "$work"
