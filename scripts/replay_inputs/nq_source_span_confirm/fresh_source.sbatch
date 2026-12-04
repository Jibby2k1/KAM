#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 5 && "$2" =~ ^[a-f0-9]{64}$ && "$5" =~ ^[a-f0-9]{64}$ ]]
phase=$1
stage_pin=$2
source_input=$3
census_receipt=$4
census_sha=$5

stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
correction=$base/kam_nq_publisher_train_hf_census_v2
acquisition=$base/kam_nq_publisher_train_hf_v1
archived=$base/kam_nq_upstream_issuer_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
protocol=$stage/PROTOCOL.md
prospect=$acquisition/hf/HF_TRAIN_SOURCE_PROSPECT.md
authority=$acquisition/hf/hf-default-train.authority.v2.json
ledger=$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json

protocol_sha=c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98
prospect_sha=afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68
authority_sha=e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739
ledger_sha=15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b
correction_pin=7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845
source_pin=eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194
archive_pin=09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db

cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$correction_pin" "$correction/SOURCE.sha256" \
   "$source_pin" "$acquisition/SOURCE.sha256" "$archive_pin" "$archived/SOURCE.sha256" \
   "$protocol_sha" "$protocol" "$prospect_sha" "$prospect" "$authority_sha" "$authority" "$ledger_sha" "$ledger" \
   "$census_sha" "$census_receipt" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$correction" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$acquisition" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$archived" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$correction:$acquisition:$acquisition/hf:$archived:$archived/legacy"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

owner_key="$stage/membership-key.bin"
case "$phase" in
  seal)
    [[ "$source_input" =~ ^(6|12|24)$ ]]
    prefix=$source_input
    verify=(python -B -W error "$stage/verify_capacity_phase.py"
      --prefix "$prefix" --capacity "$census_receipt" --capacity-sha256 "$census_sha")
    "${verify[@]}"
    python -B - "$owner_key" <<'PY'
import os
from pathlib import Path
from sys import argv

from run_source_census import owner_key

path = Path(argv[1])
if not os.path.lexists(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(os.urandom(32))
        stream.flush()
        os.fsync(stream.fileno())
owner_key(path)
PY
    sealed="$stage/sealed-$SLURM_JOB_ID"
    python -B "$acquisition/hf/run_hf_train_census.py" --protocol "$prospect" --protocol-sha256 "$prospect_sha" \
      --authority "$authority" --shard-root "$acquisition/shards" --nq-manifests "$acquisition/manifests" \
      --tokenizer-root "$model" --max-prefix "$prefix" --out "$sealed" --extra-ledger "$ledger" \
      --extra-ledger-sha256 "$ledger_sha" --seal --hmac-key "$owner_key"
    "${verify[@]}" --seal "$sealed/source-capacity.safe.json"
    ;;
  materialize)
    [[ "$source_input" == engineering || "$source_input" == confirmation ]]
    role=$source_input
    python -B -W error "$stage/fixture_materialize_fresh_spans.py"
    [[ "${census_receipt##*/}" == source-capacity.safe.json ]]
    exec python -B "$stage/materialize_fresh_spans.py" --protocol "$protocol" --protocol-sha256 "$protocol_sha" \
      --source-protocol "$prospect" --source-protocol-sha256 "$prospect_sha" --source-directory "${census_receipt%/*}" \
      --authority "$authority" --shard-root "$acquisition/shards" --tokenizer-root "$model" \
      --source-receipt-sha256 "$census_sha" --history-ledger-sha256 "$ledger_sha" \
      --hmac-key "$owner_key" --role "$role" --out "$stage/$role-materialization-$SLURM_JOB_ID"
    ;;
  *) exit 64 ;;
esac
