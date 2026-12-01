#!/usr/bin/env bash
#SBATCH --cpus-per-task=5
#SBATCH --mem=25G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_adapter_portable_latency_dec01_v1"
owner="$root/kam_llama_local_mixer_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
govreport="$root/kam_govreport_ppl_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$owner:$wiki:$govreport:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
exec python -B benchmark_kam_adapter_portable_latency.py run "$stage" --original "$model" --owner "$owner" \
  --govreport "$govreport" --hardware "${KAM_PORTABLE_HARDWARE:?}" --seed "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
