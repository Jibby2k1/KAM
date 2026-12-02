#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e176-native-seal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
stage=$1
model=$2
fit_path=$3
work=$4
data_sha=$5
cd "$stage"
sha256sum -c SHA256SUMS --quiet
test ! -e "$fit_path/new-held.npy"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$stage/source_repo:$stage/source_repo/scripts:$model/runtime"
exec python -B runner.py seal --data "$fit_path" --work "$work" --data-sha "$data_sha"
