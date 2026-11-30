#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_live_selector_scale_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
old="$root/kam_live_token_factorial_nov28_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$old:$qasper:$qasper/control:$PYTHONPATH"
test ! -e pg19/scale-validation-selection.json
python -B kam_live_selector_scale.py selection "$work/pg19"
test -s pg19/scale-validation-selection.json
