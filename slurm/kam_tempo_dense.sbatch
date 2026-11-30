#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:32:00
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_tempo_dense_bounded_nov30_v2"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$work:$root/kam_scifact_verification_nov30_v1:$binding/scripts:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_tempo_dense.py run "$work" "$root/kam_nonlinear_natural/assets" "$binding" --domain "${1:?}"
