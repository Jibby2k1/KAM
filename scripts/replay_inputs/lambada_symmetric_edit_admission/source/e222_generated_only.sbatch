#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e222-generated-only
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
[[ "$#" == 5 ]] || { printf '%s\n' 'Expected E222 stage, exact E214 stage, registered model root, fresh output parent and expected E222 manifest SHA.' >&2; exit 2; }
stage=$(cd "$1" && pwd)
source=$(cd "$2" && pwd)
model=$(cd "$3" && pwd)
work=$(cd "$4" && pwd)
cd "$stage"
test "$(sha256sum E222_STAGE.sha256 | cut -d' ' -f1)" = "$5"
sha256sum -c E222_STAGE.sha256 --quiet
cd "$source"
sha256sum -c E214_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$source:$model:$model/runtime:$model/repo/scripts:$model/repo"
run="$work/e222-generated-${SLURM_JOB_ID:?}"
mkdir -m 700 "$run"
cd "$stage"
exec python -B gpu_generated_preflight.py --model-root "$model" --output "$run/generated-receipt.json"
