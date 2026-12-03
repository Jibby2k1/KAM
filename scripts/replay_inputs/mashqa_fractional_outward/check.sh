#!/bin/sh
set -eu
source_dir=$1
safe=$2
py=$3
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E584_STAGE.sha256
else
  shasum -a 256 -c E584_STAGE.sha256
fi
receipt=$(mktemp)
trap 'rm -f "$receipt"' EXIT
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$py" -B fixture_e584.py --e569-source "$source_dir" --e569-safe "$safe" --full-shape > "$receipt"
cmp "$receipt" generated.safe.json
printf '%s\n' 'Reproduced the outward arithmetic, fractional witness and full-shape fixtures.'
