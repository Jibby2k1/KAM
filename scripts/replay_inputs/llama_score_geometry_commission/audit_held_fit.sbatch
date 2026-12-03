#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
fit=$2
musique=$3
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet NATIVE_STAGE.sha256
(cd sealed; sha256sum -c --quiet selection.sha256)
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

matches=()
for file in pool-fit.*/held-fit.safe.json; do
    if [[ "$file" -ef held-fit.safe.json ]]; then
        matches+=("${file%/*}/held.private.npz")
    fi
done
[[ ${#matches[@]} == 1 ]]

exec python -B audit_fit_source_binding.py --qualification "$fit/qualification.safe.json" \
    --source "$fit/fit.private.json" "$musique/development.private.json" "$musique/held.private.json" \
    --tape sealed/fit-merged.private.npz development-fit.private.npz "${matches[0]}" \
    --seal sealed/selection.safe.json --out held-fit-binding.safe.json
