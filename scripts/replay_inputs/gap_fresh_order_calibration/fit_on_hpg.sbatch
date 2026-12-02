#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e209-gap-offset
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
base=$1
run=$2
seal=$3
terminal=$4
out=$5
cd "$base/source"
sha256sum -c E209_READER_STAGE.sha256 --quiet
sha256sum -c E191_READER_INPUTS.sha256 --quiet
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B analyze_e209.py fit --role calibration --run "$run"   --source "$base/calibration-input/role-source-receipt.json" --source-pin 6cdb58cc79199549b52771e0fc36570590d8542d4fbdbf68f3421d1d751c17fd   --seal "$seal" --terminal-pin "$terminal" --output "$out"
