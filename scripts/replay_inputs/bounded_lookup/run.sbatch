#!/bin/bash -l
#SBATCH --account=uf-sps
#SBATCH --partition=hpg-turin
#SBATCH --job-name=kam-bounded-reader-epyc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=1G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
stage="${1:?}"
pin="${2:?}"
cd "$stage"
printf '%s  stage.sha256\n' "$pin" | sha256sum -c
sha256sum --strict -c stage.sha256
module load pytorch/2.8.0
unset PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage"
jobdir="$stage/job-${SLURM_JOB_ID:?}"
mkdir -m 700 "$jobdir"
exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=verbose,cores \
  bash "$stage/run-bound.sh" "$stage" "$jobdir"
