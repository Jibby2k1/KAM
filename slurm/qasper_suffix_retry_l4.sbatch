#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
set -euo pipefail
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
runtime="$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$runtime:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_verified_response_cache.py run "$work" "$qasper" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" 731211 --repair-trace qasper-l4-cache-divergence-trace.json --retry-rejected
