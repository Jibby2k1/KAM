#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e214-lambada-grade
#SBATCH --time=00:06:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
umask 077
stage=$1
shift
cd "$stage"
for manifest in E214_STAGE.sha256 E200_GRADER.sha256 E200_STAGE.sha256 E190_STAGE.sha256 INHERITED_E180.sha256; do
  sha256sum -c "$manifest" --quiet
done
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -B grade_layerwise.py "$@"
