#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:06:00
#SBATCH --job-name=kam-siqa-e350-seal
set -euo pipefail
umask 077
root=$(cd "$1" && pwd)
pin=$2
reader="$root/stage-v1"
audit="$root/audit-v2"
shared=/blue/uf-dsi/rvalle1
piqa="$shared/kam_e346_piqa_dev_20261202_v1"
cd "$reader"
printf '%s  E350_READER.sha256\n' 69910dce121a6de9df904643cb5195c6f62a417aadbc00fa5182861259664caa | sha256sum -c --quiet
sha256sum -c --quiet E350_READER.sha256
cd "$audit"
printf '%s  E350_AUDIT.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E350_AUDIT.sha256
module load pytorch/2.8.0
export PYTHONPATH="$reader"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B seal_e350.py --piqa "$piqa/stage-v1" --piqa-audit "$piqa/audit-v1" \
       --e334 "$shared/kam_e334_quartz_dev_20261202_v1/stage-v1" \
       --e314 "$shared/kam_e314_ropes_dev_20261202_v1/stage-v2" \
       --inference "$root/owner-blind-v1" --results "$root/results-v1" --output "$root/seven-qualified-v2.safe.json"
