#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
base=/blue/uf-dsi/$USER
original=$base/kam_ncg_publication_source_v1
grammar=$base/kam_ncg_grammar_diagnostic_v1
owner=$base/kam_ncg_publication_source_data_v1
stage=$SLURM_SUBMIT_DIR
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 \
  7bf40ffcde7b7f5cfed2ade5a0d635352dde71e56d29fc7b9f97357ffdba7a49 "$original/SOURCE.sha256" \
  285df635078e2641fdc8f7590aa1cb86945e0685259a7dbf83ba86b93892f322 "$grammar/SOURCE.sha256" \
  | sha256sum --strict --quiet -c
for code in "$stage" "$original" "$grammar"; do (cd "$code" && sha256sum --strict --quiet -c SOURCE.sha256); done
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$original:$grammar"
exec python -B -W error reconcile_placement.py --metadata "$original" --protocol "$original/PROSPECT.md" \
  --protocol-sha256 fd06bae290bb1a9d1fd91746c3d773bf65f4796da6f1e09159acac684311291c \
  --lock-sha256 11f0a981138543f8894e1b21e38d9cb558f7b66c8dcb39eebae613f7acaf1faa \
  --rights "$original/SOURCE_TERMS.json" --rights-sha256 0dd6b92eff8a45cd53215ba7a065a4eacd4589e4a77d3d36562243d0110c9952 \
  --owner-root "$owner" --snapshot-sha256 8c6744012514e0abcb01799c0a709fdea9a14c98d52126fc00515b4fb85a6a6d \
  --prior-safe "$grammar/source-format-54241456.safe.json" --prior-safe-sha256 0c633f0214d8e3ad3825586576126cabe0f75c90831d7f03575154db989ea2f2 \
  --prior-grammar-safe "$stage/grammar-54242528.safe.json" --prior-grammar-safe-sha256 bf51d1368a04a598842da412d8922782e95d89090fbf3ae6079e318177789b30
