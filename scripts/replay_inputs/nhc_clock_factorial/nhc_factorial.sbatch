#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-nhc-factorial
#SBATCH --chdir=/blue/bala1s/rvalle1/kam_nhc_clock_factorial_dec01_v1
#SBATCH --output=slurm-%j.out
set -euo pipefail
umask 077
module load pytorch/2.8.0
base=/blue/bala1s/rvalle1
stage="$base/kam_nhc_clock_factorial_dec01_v1"
model="$base/kam_llama3_factorial_v1"
reference="$base/kam_nhc_issuer_cutoff_dec01_v1"
sha256sum -c transport.sha256 --quiet
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$model:$model/runtime:$model/repo/scripts:$model/repo"
exec sh evaluator/run.sh "$stage/run-${SLURM_JOB_ID:?}" "$stage/panel-v1" "$reference/truth" \
  "$stage/oracle.py" "$base/kam_retrosheet_reader_dec01_v3/score.py" \
  "$base/kam_fewrel_llama_role_dec01_v1/score.py" "$model"
