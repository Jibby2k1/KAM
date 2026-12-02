#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e432-cache-packs

set -euo pipefail
umask 077
root=$1
pin=$2
cd "$root/source-v1"
printf '%s  E432_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E432_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$root/hpg-stage-v1/seal_native_cases_e432.py" "$root/cases-v1"
for role in finqa-test contractnli-test; do
 p="$root/cases-v1/$role"
 id=$(sha256sum "$p/benchmark.private.npz" | cut -d' ' -f1)
 python -B benchmark_e432.py --stage-sha256 "$pin" --owner-input "$p/benchmark.private.npz" --input-sha256 "$id" \
  --seal-only --output "$p/canonical.safe.json"
 sha256sum "$p/canonical.safe.json"
done
