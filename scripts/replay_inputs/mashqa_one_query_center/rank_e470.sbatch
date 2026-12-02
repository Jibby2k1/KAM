#!/usr/bin/env bash
#SBATCH --job-name=kam-e470-stock-unused
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=$1
orig=/blue/uf-dsi/rvalle1/kam_e451_mashqa_ranker_20261202_v1
held=/blue/uf-dsi/rvalle1/kam_e466_unused_train_e5_20261202_v1
cd "$root/stage-v1"
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B rank_e470.py --stage-sha256 705022999e84bd461a053d356ff690ec068928772e7d24e58b26d10df2f554b9 \
 --e450-handoff "$orig/compute-v1/handoff.safe.json" --selection "$orig/selection-v1" \
 --tokens "$held/tokens" --features "$held/encoded-v1" --lexical "$root/lexical" \
 --lexical-sha256 6e7308832c4f54521a7d5455a4fe070364aba18a017874217641dfe2ed70e30c --device cuda --output "$root/rank-v1"
