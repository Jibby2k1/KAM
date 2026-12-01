#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-expert-probe
#SBATCH --output=logs/expert-probe-%A_%a.out
#SBATCH --error=logs/expert-probe-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_expert_backward_probe_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$stage:$stage/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=scripts/profile_kam_expert_backward_probe.py
fit_manifest="$stage/fit-lock.json"
if [[ "${1:-probe}" == smoke ]]; then
  export CUDA_VISIBLE_DEVICES=""
  python -B "$runner" run "$stage" --fit-manifest "$fit_manifest" --precision highest
  exec python -B "$runner" run "$stage" --fit-manifest "$fit_manifest" --precision high
fi
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) precision=highest ;;
  1) precision=high ;;
  *) printf 'Unexpected task index %s\n' "$SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac
exec python -B "$runner" run "$stage" --fit-manifest "$fit_manifest" --device cuda --precision "$precision"
