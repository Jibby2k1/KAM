#!/usr/bin/env bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_one_pass_binding_readout_nov30_v1"
model="$root/kam_llama3_factorial_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
export PYTHONPATH="$work:$binding/scripts:$model:$model/runtime:$model/repo/scripts:$model/repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mode=${1:?Specify stage}
workers=1
[[ "$mode" != fit ]] || workers=6
export OMP_NUM_THREADS="$workers" OPENBLAS_NUM_THREADS="$workers" MKL_NUM_THREADS="$workers"
exec python -B run_kam_one_pass_binding_readout.py "$model" "$binding" "$work" "$@"
