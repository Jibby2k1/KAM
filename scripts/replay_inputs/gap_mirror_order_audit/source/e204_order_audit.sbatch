#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e204-gap-order-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
[[ "$#" == 7 ]] || { printf '%s\n' 'Expected fresh stage, original held run, held source receipt, dev decision, role gold, original held aggregate and new output.' >&2; exit 2; }
stage=$(cd "$1" && pwd)
shift
cd "$stage"
sha256sum -c E204_STAGE.sha256 --quiet
sha256sum -c E191_READBACK_INPUTS.sha256 --quiet
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH="$stage" CUDA_VISIBLE_DEVICES=""
exec python -B order_audit.py --run "$1" --source "$2" --dev-gate "$3" --gold "$4" --original-aggregate "$5" --output "$6"
