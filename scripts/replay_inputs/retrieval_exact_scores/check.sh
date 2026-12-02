#!/bin/sh
set -eu
python=${1:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e421-check.XXXXXX")
trap 'rm -f "$scratch/fixture" "$scratch/replay/fit-seal.safe.json" "$scratch/replay/aggregate.safe.json"; if [ -d "$scratch/replay" ]; then rmdir "$scratch/replay"; fi; rmdir "$scratch"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$python" -B fixture_exact_recovery_e421.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.safe.json
"$python" -B exact_recovery_e421.py --e420 source-parent --output "$scratch/replay"
cmp "$scratch/replay/fit-seal.safe.json" final-local-v1/fit-seal.safe.json
cmp "$scratch/replay/aggregate.safe.json" final-local-v1/aggregate.safe.json
printf '%s\n' 'Verified all E421 receipts and independent exact rational fixtures.'
