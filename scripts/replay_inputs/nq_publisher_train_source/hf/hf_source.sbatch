#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 3 || $# == 5 ]]
phase=$1
stage_pin=$2
prefix=$3
[[ "$stage_pin" =~ ^[a-f0-9]{64}$ && "$prefix" =~ ^(6|12|24)$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
archived=$base/kam_nq_upstream_issuer_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
prospect_sha=afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68
authority_sha=e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739
archived_pin=09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db
cd "$stage"
prospect="$stage/hf/HF_TRAIN_SOURCE_PROSPECT.md"
authority="$stage/hf/hf-default-train.authority.v2.json"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$prospect_sha" "$prospect" "$authority_sha" "$authority" \
  "$archived_pin" "$archived/SOURCE.sha256" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$archived" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$stage/hf:$archived:$archived/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

case "$phase" in
  acquire)
    [[ $# == 3 ]]
    python -B -W error "$stage/hf/fixture_hf_acquisition.py"
    exec bash "$stage/hf/acquire_hf_train.sh" "$authority" "$stage/shards" "$prefix"
    ;;
  census)
    extra=()
    if [[ $# == 5 ]]; then
      [[ "$5" =~ ^[a-f0-9]{64}$ ]]
      extra=(--extra-ledger "$4" --extra-ledger-sha256 "$5")
    fi
    python -B -W error "$stage/fixture_source_census.py"
    python -B -W error "$stage/hf/fixture_hf_train_source.py"
    exec python -B "$stage/hf/run_hf_train_census.py" --protocol "$prospect" --protocol-sha256 "$prospect_sha" \
      --authority "$authority" --shard-root "$stage/shards" --nq-manifests "$stage/manifests" \
      --tokenizer-root "$model" --max-prefix "$prefix" --out "$stage/census-$SLURM_JOB_ID" "${extra[@]}"
    ;;
  *) exit 64 ;;
esac
