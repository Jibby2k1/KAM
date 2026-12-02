#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --array=0-2%2
#SBATCH --job-name=kam-e249-fit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
out_base=$2
stage_sha=$3
fit_only=$4
source_receipt=$5
source_sha=$6
generated_receipt=$7
generated_sha=$8
history=/blue/bala1s/rvalle1/kam_tinystories_l4_pilot_dec01_v1/historical
manifest=/blue/uf-dsi/rvalle1/kam_tinystories_representation_dec01_v1/manifest.json
config_sha=d812a5819e49615db0d5845840a5d732890fafd6e4f6410a4fba8bf028ee2f82
seeds=(243071 243079 243093)
seed=${seeds[$SLURM_ARRAY_TASK_ID]}
cd "$stage"
printf '%s  %s\n' "$stage_sha" E249_FIT_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E249_FIT_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e249.py fit --history "$history" --history-manifest "$manifest" --config-sha256 "$config_sha" \
  --fit-payload "$fit_only" --source-receipt "$source_receipt" --source-sha256 "$source_sha" \
  --generated-receipt "$generated_receipt" --generated-sha256 "$generated_sha" --seed "$seed" --out "$out_base/seed-$seed"
