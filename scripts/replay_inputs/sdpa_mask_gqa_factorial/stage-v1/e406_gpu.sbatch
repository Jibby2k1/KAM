#!/usr/bin/env bash
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e406-sdpa-dispatch
set -euo pipefail
umask 077
root=$1
sha=$2
device=$3
cd "$root/stage-v1"
printf '%s  E406_STAGE.sha256\n' "$sha" | sha256sum -c --quiet
sha256sum -c --quiet E406_STAGE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
exec python -B run_e406.py --stage-sha256 "$sha" --device "$device" --output "$root/$device.safe.json"
