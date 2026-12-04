#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 4 && $2 =~ ^[0-9a-f]{64}$ && $3 == 54116568 && $4 =~ ^[0-9a-f]{64}$ ]]
cd -- "$1"
owner=$(pwd -P)
owner_pin=$2
array=$3
roster_pin=$4
[[ -O . && $(stat -c %a .) == 700 ]]
[[ -f REPORTS.tsv && ! -L REPORTS.tsv && -O REPORTS.tsv && $(stat -c %a REPORTS.tsv) == 600 ]]
printf '%s  %s\n' "$owner_pin" OWNER.sha256 "$roster_pin" REPORTS.tsv | sha256sum -c --quiet
sha256sum -c --quiet OWNER.sha256
runtime=/blue/uf-dsi/$USER
base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
prior=$runtime/kam_live_token_even_development_v2
parity=$runtime/kam_hotpot_forward_native_canary_v1
gpu=$runtime/kam_hotpot_forward_native_development_v1
spans=$runtime/kam_hotpot_forward_development_spans_v1
nulls=$runtime/kam_hotpot_forward_development_null_v1
null_pin=8d457a01fd2edf62f30727771a74f96d76977b6188a1b81ff6e6ff5654154092
null_private_pin=5068d4847636f3c5b73e1ccc6b733039b75e24a988b11abd4054a7f9a7c19c98
null_source_pin=8d0b2ff1503cea8a4db1af561afd4cdaa65835c3cb4bb0c6d2127a815faed80f
null_protocol_pin=6efd50094ebd9c75ecd7c320f5c388aae6e7d436974a1189e5c9b97957f1b00d
source_pin=1fee77d70e87f5c810e74115af7196bddd9a1b44c0308357e8152f66f81b9e5c
span_pin=2f563f6c34d0495e6d257c031623a6d16693fba2f8e2d97b8e0eb8c8ebf1dfb0
for input in "$gpu" "$prior" "$parity" "$spans" "$nulls"; do
    (cd "$input" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$parity" && sha256sum -c --quiet CANARY.sha256)
printf "%s  %s\n" "$null_source_pin" "$nulls/SOURCE.sha256" | sha256sum -c --quiet
for role in run-1 run-2; do
    (cd "$spans/$role/development-spans" && sha256sum -c --quiet SPANS.sha256)
    (cd "$nulls/$role/development-null" && sha256sum -c --quiet NULL.sha256
     printf '%s  %s\n' "$null_pin" development-null.safe.json "$null_private_pin" development-null.private.json | sha256sum -c --quiet)
done

seeds=(731201 731211 731221)
acc=$(sacct -X -n -P -j "$array" -o JobIDRaw,JobID,Account,State,ExitCode)
index=0
args=()
while IFS=$'\t' read -r seed raw pin; do
    [[ $index -lt 3 && $seed == "${seeds[index]}" && $raw =~ ^[0-9]+$ && $pin =~ ^[0-9a-f]{64}$ ]]
    printf '%s\n' "$acc" | awk -F'|' -v raw="$raw" -v task="${array}_$index" \
        '$1==raw && $2==task && ($3=="uf-sps" || $3=="uf-dsi" || $3=="joel.harley") && $4=="COMPLETED" && $5=="0:0" {++n} END {exit n!=1}'
    path="$gpu/forward-geometry-dev-$seed"
    printf '%s  %s\n' "$pin" "$path/receipt.safe.json" | sha256sum -c --quiet
    args+=(--fit "$seed" "$path" "$pin" "$raw")
    index=$((index + 1))
done < REPORTS.tsv
[[ $index == 3 ]]

source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fixture_reduce_development_geometry.py
python -B fixture_reduce_development_null.py
python -B reduce_development_null.py \
    --inputs "$work/inputs.json" --archive "$prior/outcomes.json.gz" \
    --canary "$parity/forward-geometry-canary-731201.safe.json" \
    --span-bundle "$spans/run-1/development-spans" "$span_pin" \
    --span-replay "$spans/run-2/development-spans" \
    --null-bundle "$nulls/run-1/development-null" "$null_pin" \
    --null-replay "$nulls/run-2/development-null" \
    --protocol "$owner/DEVELOPMENT_NULL_PROTOCOL.md" "$null_protocol_pin" \
    --source-manifest "$gpu/SOURCE.sha256" "$source_pin" \
    "${args[@]}" --out "$owner/development-null-calibration.safe.json"
sha256sum "$owner/development-null-calibration.safe.json"
