#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e176-dev-validation-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
self=$1
source_stage=$2
anchor=$3
cd "$self"
sha256sum -c SOURCE-EXTENSION-LOCK.sha256 --quiet
test "$(sha256sum private-publisher-doc-projection.json | cut -c1-64)" = b764ee6da6f9305e5cc8e97c868c8b374888e3786fc0fa14eafa0c1e368fe965
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B prove_reuse.py --original "$source_stage/source-audit-53738637.json" \
  --publisher-projection "$self/private-publisher-doc-projection.json" \
  --fit-source "$source_stage/source-locally-verified-v1/source-private-fit" \
  --held-source "$source_stage/source-locally-verified-v1/source-private-held" \
  --anchor "$anchor" --output "$self/dev-validation-audit-${SLURM_JOB_ID:?}.json"
