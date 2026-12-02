#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e176-source-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
stage=$1
anchor=$2
cd "$stage"
sha256sum -c SOURCE-TRANSPORT.sha256 --quiet
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B check_anchor_tapes.py \
  --fit-source source-locally-verified-v1/source-private-fit \
  --held-source source-locally-verified-v1/source-private-held \
  --source-seal-sha df78e4d452336c19fd8ef1e1596bea28a34a6fe1c549091a9cba9f1981d991a4 \
  --anchor "$anchor" \
  --code-archive-repo-projection source-locally-verified-v1/anchor-source-audit-private/code-archive-repo-projection.json \
  --code-archive-repo-projection-sha a744cf99f67e553463930affe848b78a9896847f4b9b9d139e5bb7edc7db7ae7 \
  --output "source-audit-${SLURM_JOB_ID:?}.json"
