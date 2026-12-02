#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e209-gap
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
stage=$(cd "${1:?source stage}" && pwd)
role=${2:?calibration or held}
model=$(cd "${3:?registered old E191 model root}" && pwd)
work=$(cd "${4:?existing role output parent}" && pwd)
wire=${5:?role wire}
source=${6:?role source receipt}
pin=${7:?role source receipt sha}
shift 7
[[ "$role" == calibration && "$#" == 0 || "$role" == held && "$#" == 4 ]]
cd "$stage"
sha256sum -c E209_READER_STAGE.sha256 --quiet
sha256sum -c E191_READER_INPUTS.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
args=(--role "$role" --model-root "$model" --output "$work/$role-${SLURM_JOB_ID:?}" --wire "$wire" --source "$source" --source-pin "$pin")
if [[ "$role" == held ]]; then
    args+=(--offset-file "$1" --offset-pin "$2" --dev-decision "$3" --dev-pin "$4")
fi
exec python -B score_e209.py "${args[@]}"
