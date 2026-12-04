#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

if [[ $# != 2 || ! $1 =~ ^[0-9a-f]{64}$ || ! $2 =~ ^[0-9a-f]{64}$ ]]; then
    printf 'Usage: %s SOURCE_MANIFEST_SHA PROTOCOL_SHA\n' "$0" >&2
    exit 2
fi
source_sha=$1
protocol_sha=$2

runtime="/blue/uf-dsi/$USER"
stage="$runtime/kam_twowiki_native_write_opportunity_v1"
old_score="$runtime/kam_twowiki_native_score_v1"
source_root="$runtime/kam_twowiki_native_panel_v1"
sealed="$runtime/kam_twowiki_native_panel_seal_v1"
[[ -d $stage && ! -L $stage && -O $stage ]]
cd -- "$stage"
stage=$(pwd -P)
[[ $(stat -c %a .) == 700 ]]
[[ ! -e capsule && ! -L capsule ]]

pin() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c
}

pin "$source_sha" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin "$protocol_sha" PROTOCOL.md
contract=70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9
validator=6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f
preflight=4e1f08d1bc80796e22131684ea1d75354bb2a7ef6e667d88bd3118dd150c691e
selection=d826fb7c0a4cf3ca070ee3e02740a70746595b728d5b05d9a9d8f5f8cc0b753d
pin "$contract" native_contract.py
pin "$validator" reduce_native_forward.py
cmp -s native_contract.py "$old_score/native_contract.py"
cmp -s reduce_native_forward.py "$old_score/reduce_native_forward.py"
pin "$preflight" "$source_root/run-1/source-preflight.safe.json"
pin "$preflight" "$source_root/run-2/source-preflight.safe.json"
[[ ! "$source_root/run-1/source-preflight.safe.json" -ef "$source_root/run-2/source-preflight.safe.json" ]]
pin "$selection" "$sealed/selection-lock.json"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fixture_issuer.py \
    --old-contract "$stage/native_contract.py" \
    --old-validator "$stage/reduce_native_forward.py"

key="$stage/owner-project.key"
if [[ ! -e $key && ! -L $key ]]; then
    python -B - "$key" <<'PY'
import os
import sys

fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
with os.fdopen(fd, "wb") as out:
    out.write(os.urandom(32))
    out.flush()
    os.fsync(out.fileno())
PY
fi
[[ -f $key && ! -L $key && -O $key && $(stat -c %a -- "$key") == 600 ]]

exec python -B issue_capsule.py \
    --protocol "$stage/PROTOCOL.md" \
    --panel "$sealed/run-1" \
    --replica "$sealed/run-2" \
    --source-preflight "$source_root/run-1/source-preflight.safe.json" \
    --selection-lock "$sealed/selection-lock.json" \
    --old-contract "$stage/native_contract.py" \
    --old-validator "$stage/reduce_native_forward.py" \
    --key "$key" \
    --out "$stage/capsule"
