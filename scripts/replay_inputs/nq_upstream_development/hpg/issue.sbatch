#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
stage=$SLURM_SUBMIT_DIR
source_sha=${1:?}
protocol_sha=${2:?}
[[ "$source_sha" =~ ^[a-f0-9]{64}$ && "$protocol_sha" =~ ^[a-f0-9]{64}$ ]]
cd "$stage"
[[ -O . && $(stat -c %a .) == 700 && ! -e capsule && ! -L capsule ]]
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol_sha" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source_root=/blue/uf-dsi/$USER/kam_nq_upstream_input_sources_v1
archive=/blue/bala1s/$USER/kam_nq_wide_probe_nov30_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
module load pytorch/2.8.0
source /blue/uf-dsi/$USER/venvs/kam/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$stage/legacy"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -W error "$stage/fixture_issue_nq_capsule.py"
key="$stage/owner-project.key"
if [[ ! -e "$key" && ! -L "$key" ]]; then
  python -B - "$key" <<'PY'
import os
import sys
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
with os.fdopen(fd, 'wb') as stream:
    stream.write(os.urandom(32))
    stream.flush()
    os.fsync(stream.fileno())
PY
fi
[[ -f "$key" && ! -L "$key" && -O "$key" && $(stat -c %a "$key") == 600 ]]
python -B "$stage/issue_nq_capsule.py" --archive "$archive" --sources "$source_root" --model "$model" \
  --protocol "$stage/PROTOCOL.md" --key-file "$key" --out "$stage/capsule"
