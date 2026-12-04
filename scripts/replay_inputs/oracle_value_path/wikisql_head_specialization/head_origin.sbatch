#!/usr/bin/env bash
set -euo pipefail
umask 077

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

usage() {
    printf 'Usage: %s STAGE {canary|fit|base} SOURCE_MANIFEST_SHA256 [NEW_CANARY_RECEIPT_SHA256]\n' "$0" >&2
    exit 2
}

hash_pattern='^[a-f0-9]{64}$'
[[ $# == 3 || $# == 4 ]] || usage
stage_input=$1
phase=$2
source_pin=$3
canary_pin=${4:-}
[[ $source_pin =~ $hash_pattern ]] || usage
case "$phase" in
    canary) [[ $# == 3 && -z ${SLURM_ARRAY_TASK_ID+present} ]] || usage ;;
    fit) [[ $# == 4 && $canary_pin =~ $hash_pattern && ${SLURM_ARRAY_TASK_ID:-} =~ ^[0-2]$ ]] || usage ;;
    base) [[ $# == 4 && $canary_pin =~ $hash_pattern && -z ${SLURM_ARRAY_TASK_ID+present} ]] || usage ;;
    *) usage ;;
esac

[[ -d $stage_input && ! -L $stage_input ]] || fail "A regular new owner stage is required."
cd -P -- "$stage_input"
stage=$PWD
[[ -O . && $(stat -c %a .) == 700 ]] || fail "The new stage must be an owner-only directory."
runtime="/blue/uf-dsi/$USER"
base="/blue/bala1s/$USER"
prior="$runtime/kam_oracle_address_value_v2"
wiki="$runtime/kam_wikisql_strict_compact_v1"
residual="$runtime/kam_wikisql_residual_patch_v1"
preoption="$runtime/kam_wikisql_preoption_v2"
edge="$runtime/kam_wikisql_edge_bundle_v1"
band="$runtime/kam_wikisql_layer_band_dev_v1"
held="$runtime/kam_wikisql_held_edge_v1"
geometry="$runtime/kam_wikisql_band_source_specificity_v2"
old_head="$runtime/kam_wikisql_head_geometry_v1"
root="$base/kam_llama3_factorial_v1"
source="$base/kam_live_token_factorial_nov28_v1"
work="$base/kam_evidence_loss_nov28_v1"
for readonly_directory in "$prior" "$wiki" "$residual" "$preoption" "$edge" "$band" "$held" "$geometry" "$old_head" \
    "$root" "$source" "$work"; do
    normalized=$(cd -P -- "$readonly_directory" && pwd -P)
    if [[ $stage == "$normalized" || $stage == "$normalized/"* ]]; then
        fail "The head origin stage must be separate from established inputs and outputs."
    fi
done

verify_named() {
    local pin=$1 file=$2
    [[ -f $file && ! -L $file ]] || fail "Missing regular sealed input: $file"
    printf '%s  %s\n' "$pin" "$file" | sha256sum -c --strict --quiet -
}

manifest_paths() {
    awk 'NF != 2 {exit 1} {print $2}' "$1" | LC_ALL=C sort
}

source_files=(head_origin.sbatch run_head_origin.py fixture_head_origin.py HEAD_ORIGIN_PROTOCOL.md
              head-geometry-pooled.safe.json held-half-confirmation.safe.json parameter_geometry.py parameter_geometry_cpu.py
              reduce_head_geometry.py select_head_masks.py)
verify_named "$source_pin" SOURCE.sha256
listed_source=$(manifest_paths SOURCE.sha256) || fail "Malformed new SOURCE manifest."
[[ $listed_source == "$(printf '%s\n' "${source_files[@]}" | LC_ALL=C sort)" ]] \
    || fail "The new worker SOURCE manifest must contain the exact staging allowlist."
for file in "${source_files[@]}"; do
    [[ -f $file && ! -L $file ]] || fail "A new worker source is not a regular staged file: $file"
done
sha256sum -c --strict --quiet SOURCE.sha256

origin_protocol_pin=b75774ffc56d749ee2abe736d0ed8b9b3dafb7719323f021644bf7067bec9975
old_selection_pin=d3e900d8233a5a4e1bcbb47758e339ac45b296ab49644b8953debfee8ad0ebde
held_half_pin=7b76fd818966462de1b890b96b434a51f2b10a8aae86771305eea65a2e2312c3
geometry_manifest_pin=4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e
verify_named "$origin_protocol_pin" HEAD_ORIGIN_PROTOCOL.md
verify_named "$old_selection_pin" head-geometry-pooled.safe.json
verify_named "$held_half_pin" held-half-confirmation.safe.json
verify_named 1fd4d72d11e5c82c59286ea7bdc886e11f6eb3cd4b02e555d2a0b38f9be8637c parameter_geometry.py
verify_named 1285c7d34d12f707f1b8413740dd490befb05bfc93c988fcec3fcf0c0798a19f parameter_geometry_cpu.py
verify_named 3187ef343bee8da1f52fc5d9534a3956f2c96559ecc86132f4f9febef79ebc6e reduce_head_geometry.py
verify_named 7a66f3893f08edc2c65eb63f2baf9f5fc19289d4c0f193ff68926714bff55018 select_head_masks.py

canary=head-origin-canary.safe.json
if [[ $phase == canary ]]; then
    [[ ! -e $canary && ! -L $canary && ! -e CANARY.sha256 && ! -L CANARY.sha256 ]] \
        || fail "A new canary output or manifest already exists."
else
    [[ -f CANARY.sha256 && ! -L CANARY.sha256 && -O $canary && $(stat -c %a "$canary") == 600 ]] \
        || fail "A sealed owner-only head origin canary is required."
    listed_canary=$(manifest_paths CANARY.sha256) || fail "Malformed new CANARY manifest."
    [[ $listed_canary == "$(printf '%s\n' SOURCE.sha256 "$canary" | LC_ALL=C sort)" ]] \
        || fail "The new canary manifest must bind exactly its receipt and SOURCE manifest."
    sha256sum -c --strict --quiet CANARY.sha256
    verify_named "$canary_pin" "$canary"
fi

# The previous job bundle and its outputs stay in their original directories.
for dependency in "$prior" "$wiki" "$residual" "$preoption" "$edge" "$band" "$held" "$geometry"; do
    (cd -- "$dependency" && sha256sum -c --strict --quiet SOURCE.sha256)
done
(cd -- "$preoption" && sha256sum -c --strict --quiet NATIVE.sha256)
(cd -- "$geometry" && sha256sum -c --strict --quiet STOCK.sha256)
(
    cd -- "$old_head"
    verify_named 55f36dfb05d905eb0152ddf92cd638fb1eaeb5b2c7940c6bf210913f8cb00935 SOURCE.sha256
    verify_named c03c3ef29e92c5e63d5fdea8ff9023663419d1f8310fee566536b2ca077dfa1e CANARY.sha256
    sha256sum -c --strict --quiet SOURCE.sha256
    sha256sum -c --strict --quiet CANARY.sha256
    verify_named 8bd62f980285a58e909b44032ac0964c5e4ec66c6bad0e578c9279e26e7a318d head-geometry-canary-731201.safe.json
    verify_named 3bf7dacbca17a842a34d80c26a11012f60920089e09be3fe3da586c748ed6161 head-geometry-731201.safe.json
    verify_named 97f799638f71911ed6d9311052aeb5533c0bf7f7a08a7198a90b51109dd3fe3e head-geometry-731211.safe.json
    verify_named 1339bcafdd954a7ad50d9ab278808d7317786ef62159bf272d3e3c65e4b349fe head-geometry-731221.safe.json
)

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
source_leaf="$held/replay/scripts/replay_inputs/wikisql_held_edge_source"
export PYTHONPATH="$stage:$old_head:$geometry/code/wikisql_band_source_specificity:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

seeds=(731201 731211 731221)
args=(
    "$phase" --root "$root" --stage "$stage"
    --origin-protocol "$stage/HEAD_ORIGIN_PROTOCOL.md" --origin-protocol-sha256 "$origin_protocol_pin"
    --geometry-stage "$geometry/geometry" --geometry-manifest-sha256 "$geometry_manifest_pin"
    --wire "$residual/short.wire.private.json" --development-receipt "$geometry/layer-band-development.safe.json"
    --held-half-receipt "$stage/held-half-confirmation.safe.json"
    --head-selection "$stage/head-geometry-pooled.safe.json" --head-selection-sha256 "$old_selection_pin"
)
if [[ $phase != base ]]; then
    seed=${seeds[${SLURM_ARRAY_TASK_ID:-0}]}
    args+=(--source "$source" --work "$work" --seed "$seed"
           --endpoint-geometry "$old_head/head-geometry-$seed.safe.json"
           --archived-band-tape "$band/layer-band-$seed.private.json" --edge-development-receipt "$band/edge-bundle.safe.json")
fi
if [[ $phase != canary ]]; then
    args+=(--canary-receipt "$stage/$canary" --canary-receipt-sha256 "$canary_pin")
fi

if [[ $phase != canary ]]; then
    exec python -B "$stage/run_head_origin.py" "${args[@]}"
fi

python -B "$stage/fixture_head_origin.py"
python -B "$stage/run_head_origin.py" "${args[@]}"
[[ -O $canary && -f $canary && ! -L $canary && $(stat -c %a "$canary") == 600 ]] \
    || fail "The native canary did not produce a regular owner-only receipt."
temporary=$(mktemp .head-origin-canary-manifest.XXXXXX)
trap 'rm -f -- "$temporary"' EXIT
sha256sum "$canary" SOURCE.sha256 > "$temporary"
ln -- "$temporary" CANARY.sha256
