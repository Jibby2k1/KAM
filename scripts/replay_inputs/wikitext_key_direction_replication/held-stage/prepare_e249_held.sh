#!/usr/bin/env bash
prepare_e249_held() {
    stage=$(cd "$1" && pwd)
    stage_sha=$2
    source_receipt=$3
    generated_receipt=$4
    generated_sha=$5
    history=/blue/bala1s/rvalle1/kam_tinystories_l4_pilot_dec01_v1/historical
    history_manifest=/blue/uf-dsi/rvalle1/kam_tinystories_representation_dec01_v1/manifest.json
    source_sha=02cbad09e842e0307fa3e2a61a53b1a33310d632f37e5b15307608a0f07ee14f
    config_sha=d812a5819e49615db0d5845840a5d732890fafd6e4f6410a4fba8bf028ee2f82
    cd "$stage"
    printf '%s  %s\n' "$stage_sha" E249_HELD_STAGE.sha256 | sha256sum -c --quiet
    sha256sum -c E249_HELD_STAGE.sha256 --quiet
    readiness=(--source-receipt "$source_receipt" --source-sha256 "$source_sha" --generated-receipt "$generated_receipt" --generated-sha256 "$generated_sha" --config-sha256 "$config_sha")
    module load pytorch/2.8.0
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
}
