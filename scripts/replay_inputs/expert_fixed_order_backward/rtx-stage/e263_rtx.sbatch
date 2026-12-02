#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:09:00
#SBATCH --job-name=kam-e263-expert-rtx
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
manifest=$3
e258=$(cd "$4" && pwd)
prior=$5
cd "$stage"
printf '%s  E263_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E263_STAGE.sha256 --quiet
(cd "$e258"
 printf '%s  E258_STAGE.sha256\n' d17957d15fff2a17d8113602f50dcf05e6f74b3e076160676d5d27eccbe041b3 | sha256sum -c --quiet
 sha256sum -c E258_STAGE.sha256 --quiet)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_CACHE_DIR="$out/triton-$SLURM_JOB_ID"
export PYTHONPATH="$e258:$e258/scripts"
exec python -B "$stage/run_e263.py" --e258-aggregate "$prior" --output "$out/run-$SLURM_JOB_ID"
