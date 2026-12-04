#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ ]]
cd -- "$1"
stage=$(pwd -P)
[[ -O . && $(stat -c %a .) == 700 ]]
printf '%s  %s\n' "$2" SOURCE.sha256 | sha256sum -c --quiet
sha256sum -c --quiet SOURCE.sha256
runtime=/blue/uf-dsi/$USER
base=/blue/bala1s/$USER
prior=$runtime/kam_twowiki_forward_source_v1
historical=$runtime/kam_cross_source_2wiki_publisher_v2
publisher_dev=$base/kam_nonlinear_natural/cross_dataset_wikipedia_v1/twowiki.parquet
tokenizer=$base/kam_llama3_factorial_v1/model
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$stage:$stage/scripts/replay_inputs/live_token_even_route"
python -B fixture_render_null.py --tokenizer-dir "$tokenizer"
python -B fixture_render_capacity.py "$prior/source_capacity.py"
python -B run_render_capacity.py --source-driver "$prior/source_capacity.py" \
  --source-receipt "$prior/2wiki-forward-source-capacity.safe.json" --source-protocol "$prior/TWOWIKI_SOURCE_PROTOCOL.md" \
  --repo "$stage" --train "$historical/2wiki-train.parquet" --dev "$publisher_dev" --old-receipt "$historical/qualification.safe.json" \
  --old-reservations "$prior/old-reservations.private.json" --supplement "$prior/supplement-reservations.private.json" \
  --renderer "$stage/render_null.py" --renderer-sha256 f887d04cb4eeb3c241c3327d4029d1217cc61f5c5317d2467949f47b5091865e \
  --tokenizer-dir "$tokenizer" --protocol "$stage/TWOWIKI_RENDER_PROTOCOL.md" \
  --protocol-sha256 76eb50ec676731e7aac79023e503abf76d4f1d795dfea2fc3dc79f3607921541 \
  --out "$stage/2wiki-forward-render-capacity.safe.json"
sha256sum "$stage/2wiki-forward-render-capacity.safe.json"
