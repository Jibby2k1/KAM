#!/usr/bin/env bash
#SBATCH --account=uf-sps
#SBATCH --partition=hpg-turin
#SBATCH --job-name=kam-parallel-top-four-x86
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --threads-per-core=1
#SBATCH --mem=3G
#SBATCH --time=00:06:00
#SBATCH --output=logs/parallel-x86-%j.out
#SBATCH --error=logs/parallel-x86-%j.err
set -euo pipefail
stage=${1:?stage path}
locksha=${2:?sealed manifest SHA-256}
output="$stage/run-${SLURM_JOB_ID}"
cd "$stage"
bash "$stage/prepare.sh" "$stage" "$output" "$locksha"
unset PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=2 --cpu-bind=verbose,threads \
  /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B "$stage/runner.py" run --output "$output"
