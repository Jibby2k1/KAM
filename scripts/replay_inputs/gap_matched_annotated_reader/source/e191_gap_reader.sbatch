#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e191-gap-reader
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
stage=$(cd "${1:?score stage directory}" && pwd)
role=${2:?dev or held role}
model=$(cd "${3:?registered E164/E171 Llama directory}" && pwd)
work=$(cd "${4:?role-specific output parent}" && pwd)
wire=${5:?absolute role wire path}
source=${6:?absolute source receipt path}
source_sha=${7:?source receipt sha256}
shift 7
[[ "$role" == dev || "$role" == held ]]
[[ "$role" == dev && "$#" == 0 || "$role" == held && "$#" == 2 ]]
cd "$stage"
sha256sum -c SOURCES.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
args=(--role "$role" --model-root "$model" --work "$work/$role-run-${SLURM_JOB_ID:?}" --wire "$wire" --source "$source" --source-sha "$source_sha")
if [[ "$role" == held ]]; then
    args+=(--dev-decision "$1" --dev-sha "$2")
fi
exec python -B reader.py "${args[@]}"
