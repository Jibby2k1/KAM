#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_rank8_prefill_dec01_v1"
original="$root/kam_linear_full_corpora_dec01_v1"
rank="$root/kam_linear_rank_truncation_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
owner="$root/kam_llama_local_rank_dec01_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
mixer_owner="$root/kam_llama_local_mixer_nov30_v1"
portable="$root/kam_adapter_portable_latency_dec01_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
gov="$root/kam_govreport_ppl_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$original:$rank:$owner:$transfer:$mixer_owner:$portable:$wiki:$qasper:$qasper/control:$PYTHONPATH"
exec python -B benchmark_kam_rank8_prefill.py run "$stage" --owner "$owner" --model "$model" \
  --govreport "$gov" --hardware "${KAM_RANK8_HARDWARE:?}"
