#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mathlib_clock_isolation_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$root/kam_longbench_v2_nov30_v1:$root/kam_mathlib_typed_clock_nov30_v1:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
for index in "$@"; do
    python -B eval_kam_clock_isolation.py run "$stage" "$model" "$root/kam_wikitext103_full_nov30_v1/wikitext-manifest.json" "$index"
done
