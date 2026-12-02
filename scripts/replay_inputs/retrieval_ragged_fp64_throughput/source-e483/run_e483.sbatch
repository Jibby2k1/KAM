#!/usr/bin/env bash
#SBATCH --job-name=kam-e483-fp64-bind
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=$1
parent=/blue/uf-dsi/rvalle1/kam_e478_full_solver_20261202_v1
cd "$parent"
printf '%s  E478_STAGE.sha256\n' 878386f1cd28395c8470e0d5a2e1677bd3318088d87e795f6827f68b28a5b36a | sha256sum -c --quiet
sha256sum -c --quiet E478_STAGE.sha256
cd "$root"
sha256sum -c --quiet E483_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec srun --cpu-bind=cores python -B "$parent/solver_e478.py" --output "$root/rtx.safe.json"
