#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
source=$2
mode=$3
cd "$stage"
sha256sum -c --quiet NATIVE_STAGE.sha256
(cd sealed; sha256sum -c --quiet selection.sha256)
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source_path="$source/held.private.json"
read -r source_pin _ < <(sha256sum "$source_path")

shards=()
case "$mode" in
    fit)
        for index in {0..11}; do
            part="held-fit-$index.private.npz"
            test "$(stat -c %a "$part")" = 600
            read -r digest _ < <(sha256sum "$part")
            shards+=(--shard "$part" "$digest")
        done
        [[ ! -e held-fit.safe.json ]]
        pending=$(mktemp -d "$stage/pool-fit.XXXXXXXX")
        merged="$pending/held.private.npz"
        python -B merge_fit_tapes.py --source "$source_path" --source-pin "$source_pin" \
            --role held "${shards[@]}" --out "$merged"
        read -r held_pin _ < <(sha256sum "$merged")
        read -r fit_pin _ < <(sha256sum sealed/fit-merged.private.npz)
        read -r dev_pin _ < <(sha256sum development-fit.private.npz)
        read -r selection_pin _ < <(sha256sum sealed/selection.safe.json)
        python -B fit_loss_grid.py assess --fit sealed/fit-merged.private.npz --development development-fit.private.npz \
            --pin "$fit_pin" "$dev_pin" --held-source-pin "$source_pin" --held "$merged" --held-pin "$held_pin" \
            --selection sealed/selection.safe.json --selection-pin "$selection_pin" --out "$pending/held-fit.safe.json"
        ln "$pending/held-fit.safe.json" held-fit.safe.json
        ;;
    natural)
        model=/blue/bala1s/$USER/kam_llama3_factorial_v1
        prior=/blue/bala1s/$USER/kam_e230_vendor_llama_qkv_20261202_v1/result/e230-qkv-53756278
        export PYTHONPATH="$prior/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
        for index in {0..11}; do
            part="held-natural-$index.private.json"
            receipt="held-natural-$index.safe.json"
            test "$(stat -c %a "$part")" = 600
            shards+=(--shard "$part" "$receipt")
        done
        [[ ! -e held-natural.safe.json ]]
        pending=$(mktemp -d "$stage/pool-natural.XXXXXXXX")
        python -B merge_natural_trials.py --source "$source_path" --pin "$source_pin" \
            --role held "${shards[@]}" --out "$pending/held-natural.safe.json"
        ln "$pending/held-natural.safe.json" held-natural.safe.json
        ;;
    *) exit 2 ;;
esac
