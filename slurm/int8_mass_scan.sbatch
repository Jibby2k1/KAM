#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=55G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_int8_mass_scan_nov30_v1"
original="$KAM_HPG_ROOT/kam_qasper_open_answer_nov29_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
cache="$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1"
case "$SLURM_JOB_PARTITION" in
 hpg-rtx6000) device="NVIDIA RTX PRO 6000 Blackwell Server Edition" ;;
 hpg-turin) device="NVIDIA L4" ;;
 *) exit 64 ;;
esac
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$cache:$qasper:$qasper/control:$PYTHONPATH"
exec python -B benchmark_kam_int8_mass_scan.py "$work" "$original" "$qasper" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" "$device"
