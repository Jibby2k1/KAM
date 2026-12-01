#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-nhc-clock
set -euo pipefail
umask 077
module load pytorch/2.8.0
base=/blue/bala1s/rvalle1
current="$base/kam_nhc_issuer_cutoff_dec01_v1"
model="$base/kam_llama3_factorial_v1"
helper="$base/kam_retrosheet_reader_dec01_v3/score.py"
cuda="$base/kam_fewrel_llama_role_dec01_v1/score.py"
cd "$current"
sha256sum -c SHA256SUMS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$current:$model:$model/runtime:$model/repo/scripts:$model/repo"
python -B nhc_grade.py --fixture
python -B nhc_reader.py score --work "$current" --helper "$helper" --loader "$cuda" --model "$model" --backend cuda
exec python -B nhc_grade.py --work "$current"
