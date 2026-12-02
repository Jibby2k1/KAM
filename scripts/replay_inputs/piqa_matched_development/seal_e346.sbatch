#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:06:00
#SBATCH --job-name=kam-piqa-e346-seal
set -euo pipefail
umask 077
root=$(cd "$1" && pwd)
audit=$(cd "$root/audit-v1" && pwd)
reader=$(cd "$root/stage-v1" && pwd)
cd "$reader"
printf '%s  E346_READER.sha256\n' 63630fddd23451fc0627464ad5bb3f5ab89bd7ce626cdc6bfbb72b0ade0567d3 | sha256sum -c --quiet
sha256sum -c --quiet E346_READER.sha256
cd "$audit"
printf '%s  E346_GRADE.sha256\n' 517378b798e65758095b44fd22541e020f495d92b815a4c668e494ccf379ac38 | sha256sum -c --quiet
head -1 E346_GRADE.sha256 | sha256sum -c --quiet
module load pytorch/2.8.0
export PYTHONPATH="$reader"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B seal_e346.py --e334 /blue/uf-dsi/rvalle1/kam_e334_quartz_dev_20261202_v1/stage-v1 \
       --e314 /blue/uf-dsi/rvalle1/kam_e314_ropes_dev_20261202_v1/stage-v2 --results "$root/results-v1" \
       --inference "$root/owner-inference-v1" --output "$root/seven-qualified-v1.safe.json"
