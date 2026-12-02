#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e279-packed-route
set -euo pipefail
umask 077
cd "$1"
echo "$2  E279_STAGE.sha256" | sha256sum -c --quiet
for key in E{258,271,274,279}_STAGE.sha256; do sha256sum -c "$key" --quiet; done
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/scripts"
export TRITON_CACHE_DIR="$3/triton-$SLURM_JOB_ID"
python -B run_e279.py --fixture --output "$3/fixture-$SLURM_JOB_ID.json"
# Repeat the original generated fixture on the original x86/PyTorch runtime.
printf '%s  %s\n' 4fa9b519c6e492b5e15587e9ba6bf26e758af6e9c37639bca375a2cb808dd60a "$3/fixture-$SLURM_JOB_ID.json" | sha256sum -c --quiet
exec python -B run_e279.py --output "$3/aggregate-$SLURM_JOB_ID.json"
