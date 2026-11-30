#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_multilayer_evidence_probe_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
nq="$KAM_HPG_ROOT/kam_nq_wide_probe_nov30_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$squad:$nq:$qasper:$qasper/control:$PYTHONPATH"
python -B eval_kam_multilayer_evidence_probe.py fit "$work" "$nq/qasper-full-width-lock.json" "$qasper/choice.json" "$work/multilayer-probe-choice.json"
sha256sum multilayer-probe-choice.json
