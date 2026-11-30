#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_binding_bilinear_capacity_nov30_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
export PYTHONPATH="$work:$binding/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B eval_kam_binding_bilinear_capacity.py "${1:?Specify fit or test}" "$work" "$binding"
