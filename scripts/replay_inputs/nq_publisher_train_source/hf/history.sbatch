#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
root=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
prior=/blue/bala1s/$USER
stage=$base/kam_nq_publisher_train_hf_v1
stage_pin=eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194
cd "$root"
printf '%s  %s\n' "$1" SOURCE.sha256 "$stage_pin" "$stage/SOURCE.sha256" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stage" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$stage/fixture_project_history.py"
out="$root/projection-$SLURM_JOB_ID"
python -B "$stage/project_history.py" --out "$out" \
  --nq-manifest-dir "$stage/manifests" --nq-parquet-dir "$base/kam_nq_upstream_input_sources_v1" \
  --hotpot-archive-dir "$prior/kam_live_token_factorial_nov28_v1" \
  --twowiki-fit "$base/kam_cross_source_2wiki_publisher_v2/fit.private.json" \
  --evidence-fit "$root/evidence-manifest.json"
sha256sum "$out/coverage.safe.json" "$out/extra-history.private.json"
