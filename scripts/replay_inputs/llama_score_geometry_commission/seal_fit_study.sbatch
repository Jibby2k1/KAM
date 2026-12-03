#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
fit_root=$2
musique_root=$3
cd "$stage"
test "$(stat -c %a .)" = 700
sha256sum -c --quiet NATIVE_STAGE.sha256
[[ ! -e sealed && ! -L sealed ]]
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

declare -a source_pins
pin_text=$(python -B - "$fit_root/qualification.safe.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    result = json.load(handle)
assert result["qualified"] is True and result["fit_qualified"] == 64
assert result["retained_roles"]["held"]["n"] == 96
assert result["retained_roles"]["development"]["n"] == 8
print(result["fit_private_sha256"])
print(result["retained_roles"]["development"]["private_sha256"])
print(result["retained_roles"]["held"]["private_sha256"])
PY
)
mapfile -t source_pins <<< "$pin_text"
[[ ${#source_pins[@]} == 3 ]]
for role_path in "$fit_root/fit.private.json" "$musique_root/development.private.json" "$musique_root/held.private.json"; do
    test -f "$role_path"
    test "$(stat -c %a "$role_path")" = 600
done
printf '%s  %s\n' \
    "${source_pins[0]}" "$fit_root/fit.private.json" \
    "${source_pins[1]}" "$musique_root/development.private.json" \
    "${source_pins[2]}" "$musique_root/held.private.json" | sha256sum -c --quiet

shards=()
for index in {0..7}; do
    part="fit-$index.private.npz"
    test "$(stat -c %a "$part")" = 600
    read -r digest _ < <(sha256sum "$part")
    shards+=(--shard "$part" "$digest")
done
pending=$(mktemp -d "$stage/seal.XXXXXXXX")
python -B merge_fit_tapes.py --source "$fit_root/fit.private.json" --source-pin "${source_pins[0]}" \
    --role fit "${shards[@]}" --out "$pending/fit-merged.private.npz"
read -r fit_pin _ < <(sha256sum "$pending/fit-merged.private.npz")
read -r dev_pin _ < <(sha256sum development-fit.private.npz)
python -B fit_loss_grid.py fit --fit "$pending/fit-merged.private.npz" --development development-fit.private.npz \
    --pin "$fit_pin" "$dev_pin" --held-source-pin "${source_pins[2]}" --out "$pending/selection.safe.json"
(cd "$pending"; sha256sum selection.safe.json > selection.sha256)
ln -sT "${pending##*/}" sealed
