#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e220-knownness-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
stage=${1:?registered stage}
shift
cd "$stage"
printf '%s  %s\n' c4dd3a2c189f157a19bbf8e79945bef0d169e70d697325325499abe046e8de67 E220_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E220_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B grade_e220.py "$@"
