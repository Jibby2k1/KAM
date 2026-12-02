#!/usr/bin/env bash
#SBATCH --job-name=kam-e478-full-fp64
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=$1
cd "$root"
sha256sum -c --quiet E478_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B solver_e478.py --output "$root/rtx.safe.json"
