#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:07:00
#SBATCH --job-name=kam-e271-expert-shape
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
manifest=$3
e258=$(cd "$4" && pwd)
prior=$5
cd "$stage"
printf '%s  E271_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E271_STAGE.sha256 --quiet
(cd "$e258"
 printf '%s  E258_STAGE.sha256\n' d17957d15fff2a17d8113602f50dcf05e6f74b3e076160676d5d27eccbe041b3 | sha256sum -c --quiet
 sha256sum -c E258_STAGE.sha256 --quiet)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_CACHE_DIR="$out/triton-$SLURM_JOB_ID"
export PYTHONPATH="$e258:$e258/scripts"
exec python -B "$stage/run_e271.py" --prior "$prior" --output "$out/run-$SLURM_JOB_ID"
