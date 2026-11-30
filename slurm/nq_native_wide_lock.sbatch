#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$squad:$qasper:$qasper/control:$PYTHONPATH"
test ! -e native-choice.json
test ! -e nq-native-test.json
exec python -B eval_kam_nq_native_wide.py lock "$work" "$work/native-choice.json"
