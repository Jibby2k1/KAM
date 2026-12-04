#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 4 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^(6|12|24)$ && "$4" =~ ^[a-f0-9]{64}$ ]]
correction_pin=$1
prefix=$2
ledger=$3
ledger_pin=$4
correction=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
acquisition=$base/kam_nq_publisher_train_hf_v1
archived=$base/kam_nq_upstream_issuer_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
source_pin=eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194
archived_pin=09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db
protocol_pin=afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68
authority_pin=e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739
prospect=$acquisition/hf/HF_TRAIN_SOURCE_PROSPECT.md
authority=$acquisition/hf/hf-default-train.authority.v2.json
cd "$correction"
printf '%s  %s\n' "$correction_pin" SOURCE.sha256 "$source_pin" "$acquisition/SOURCE.sha256" "$archived_pin" "$archived/SOURCE.sha256" \
   "$protocol_pin" "$prospect" "$authority_pin" "$authority" "$ledger_pin" "$ledger" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$acquisition" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$archived" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$correction:$acquisition:$acquisition/hf:$archived:$archived/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$correction/fixture_train_annotation.py"
python -B -W error "$acquisition/fixture_source_census.py"
python -B -W error "$acquisition/hf/fixture_hf_train_source.py"
exec python -B "$acquisition/hf/run_hf_train_census.py" --protocol "$prospect" --protocol-sha256 "$protocol_pin" \
  --authority "$authority" --shard-root "$acquisition/shards" --nq-manifests "$acquisition/manifests" \
  --tokenizer-root "$model" --max-prefix "$prefix" --out "$correction/census-$SLURM_JOB_ID" \
  --extra-ledger "$ledger" --extra-ledger-sha256 "$ledger_pin"
