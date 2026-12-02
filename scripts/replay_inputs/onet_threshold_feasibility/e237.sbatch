#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e237-threshold-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$1
stage_pin=$2
reference=$3
cd "$stage"
printf '%s  E237_STAGE.sha256\n' "$stage_pin" | sha256sum -c --quiet
sha256sum -c E237_STAGE.sha256 --quiet
(cd "$reference/source" && printf '%s  E220_STAGE.sha256\n' c4dd3a2c189f157a19bbf8e79945bef0d169e70d697325325499abe046e8de67 | sha256sum -c --quiet && sha256sum -c E220_STAGE.sha256 --quiet)
cal="$reference/calibration-grade-after-seals-v1"
held="$reference/held-grade-after-seals-v1"
cal_input="$reference/calibration-materialized-v1"
held_input="$reference/held-input"
cal_pin=$(sha256sum "$cal_input/source-receipt.json" | cut -d' ' -f1)
held_pin=5e8f0d422ea893fa16d9542a0b06db5328e90aea53b7fdc29449d9d15b7c67d0
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$reference/source"
exec python -B diagnose.py --calibration "$cal/terminals.json" "$cal_input/source-receipt.json" "$cal_input/reader-wire.json" "$cal/calibration-scorer.jsonl" "$cal_pin" --held "$held/terminals.json" "$held_input/source-receipt.json" "$held_input/reader-wire.json" "$held/held-scorer.jsonl" "$held_pin" --cal-decision "$cal/decision.json" --held-decision "$held/decision.json" --output aggregate.json
