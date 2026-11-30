#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$qasper:$qasper/control:$PYTHONPATH"
python -B diagnose_kam_static_flash_cache.py static-flash-l4-result.json --device 'NVIDIA L4'
exec python -B diagnose_kam_ragged_cached_window.py ragged-window-l4-result.json --device 'NVIDIA L4'
