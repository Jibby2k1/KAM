#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G

set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_evidence_binding_nov30_v1"
assets="$root/kam_nonlinear_natural/assets"
cd "$work"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$work/scripts"
seeds=(731201 731211 731221 731231 731241)
mode="${1:?Specify encode, fit, lock or score-all}"
case "$mode" in
    encode) exec python -B scripts/run_kam_evidence_binding.py encode "$work" "$assets" ;;
    fit|score) exec python -B scripts/run_kam_evidence_binding.py "$mode" "$work" "${seeds[SLURM_ARRAY_TASK_ID]}" ;;
    lock|score-all) exec python -B scripts/run_kam_evidence_binding.py "$mode" "$work" ;;
    *) exit 2 ;;
esac
