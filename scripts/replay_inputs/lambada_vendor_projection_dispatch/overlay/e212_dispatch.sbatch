#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e212-vendor-dispatch
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
stage=$1
model=$2
pin=$3
cd "$stage"
test "$(sha256sum E212_STAGE.sha256 | cut -d' ' -f1)" = "$pin"
sha256sum -c E212_STAGE.sha256 --quiet
sha256sum -c E192_STAGE.sha256 --quiet
sha256sum -c INHERITED_E186.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B trace_dispatch.py --model-root "$model" --work "$stage/run-${SLURM_JOB_ID:?}" --protocol 5e0769169318dac2f9ccfe949274822e74ecfdc37bea3f386fa2a66ea8523b8b --cpu-fixture 875fda2caa083d8bc12b47dd3170b53b82c821c26687f682c2ca936bb50a5afc
