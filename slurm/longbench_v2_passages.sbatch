#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
stage="$root/kam_longbench_v2_passages_nov30_v1"
prior_benchmark="$root/kam_longbench_v2_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$prior_benchmark:$root/kam_wikitext103_full_nov30_v1:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$root/kam_evidence_binding_nov30_v1/scripts:$PYTHONPATH"
if [[ "${1:?}" == pilot ]]; then
    exec python -B "$prior_benchmark/eval_kam_longbench_v2_matched.py" score "$stage" "$model" 1 --pilot
fi
exec python -B "$prior_benchmark/eval_kam_longbench_v2_matched.py" score "$stage" "$model" "${SLURM_ARRAY_TASK_ID:?}"
