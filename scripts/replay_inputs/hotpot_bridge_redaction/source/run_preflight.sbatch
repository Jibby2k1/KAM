#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
[[ $# == 3 && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && "${SLURM_JOB_PARTITION:?}" == hpg-default ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_hotpot_bridge_source_preflight_v1.* ]]
cd "$stage"
for d in "$stage" "$stage/authority" "$stage/logs" "$stage/results"; do
    [[ -d "$d" && ! -L "$d" && -O "$d" && "$(stat -c %a "$d")" == 700 ]]
done
census="$base/kam_hotpot_forward_native_source_v2"
title="$base/kam_hotpot_title_expanded_cpu.pgmTGcBO"
panels="$base/kam_twowiki_native_panel_v1"
runtime="$base/kam_twowiki_native_score_v1"
model="/blue/bala1s/$USER/kam_llama3_factorial_v1"
work="/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" authority/history.json "$3" authority/source.key \
    865d0d34bdc9777f966eaa4967369d12b1a0e0febdae5891b518f5e70fe28c30 source/SOURCE.sha256 \
    edc57d50158ed59a60e089998875c4f0a1ba18304211185478df350a1134341b BRIDGE.sha256 \
    827b1b4631dab8f5033cdd97c16b23a8a4d14fad37042dae7794da4b0b79766f "$title/SHA256SUMS" \
    f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d "$runtime/SOURCE.sha256" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
sha256sum --strict --quiet -c BRIDGE.sha256
(cd source && sha256sum --strict --quiet -c SOURCE.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONPATH="$stage/source:$stage:$census:$title:$panels:$runtime:$work:$model:$model/repo:$runtime/archived-native/scripts:$runtime/archived-native"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
out="$stage/results/preflight-$SLURM_JOB_ID"
mkdir -m 700 "$out"
exec python -B "$stage/source/compile_source.py" preflight \
    --baseline "$title/combined-title-census.safe.json" \
    --base-portable "$title/portable-reservations.private.json" \
    --additions "$title/expanded-additions.private.json" \
    --title-projection "$title/expanded-combined-title-census.safe.json" b8f76b1e23e9290f670ca5aab9784b6e9223fe194223bf552dac92577c32a004 \
    --train-0 "/blue/bala1s/$USER/kam_long_hotpot_transfer_nov28_v1/hotpot-train-0.parquet" \
    --train-1 "$base/kam_hotpot_evidence_token_source_v1/hotpot-train-1.parquet" \
    --history "$stage/authority/history.json" --history-sha256 "$2" \
    --protocol "$stage/PROTOCOL.md" --protocol-sha256 4fe4baa645e16b4151e8ba7b85684ac111281a618daf7c0f8d78a77567509f59 \
    --source-plan "$stage/source/SOURCE_PLAN.md" --source-plan-sha256 ee027f487e2d8ae60cd05230c585530b787e571ea93b3c297c34bb28d538ca51 \
    --key "$stage/authority/source.key" --key-sha256 "$3" \
    --model-root "$model" --fit-work "$work" --fit-authority "$runtime/fit-authority.json" --out "$out"
