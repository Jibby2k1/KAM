#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e200-sealed-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
stage=$1
base=$2
cd "$stage"
sha256sum -c E200_GRADER.sha256 --quiet
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$stage"
exec python -B grade_decomposition.py --historical-run "$base/kam_e190_lambada_crossover_20261202_v1/run-53742589" --run "$base/kam_e200_lambada_logit_decomposition_20261202_v1/result/run-53746818" --seal 19b436c72cc27392e99069916ab3f68d3249f3f0d04644ece0685aa8518d9dac --roles "$base/kam_e180_lambada_neighborhood_20261201_v1/grade-post-seal-v1/private-groups.json" --output "$stage/aggregate.json"
