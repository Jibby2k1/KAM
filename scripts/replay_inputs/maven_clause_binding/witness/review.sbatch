#!/bin/bash
set -euo pipefail
umask 077
phase=${1:?missing phase}
reviewer=${2:?missing reviewer}
model_root=${3:?missing model root}
preflight_sha=${4:-}
root=$SLURM_SUBMIT_DIR
parent=/blue/uf-dsi/$USER/kam_maven_witness_seal_v1
manifest_pin=9596dec134cd44cb5dc83c7be900d3b8dae54ec460c5310bf9f7a007172c8fd8
case "$reviewer" in
  llama) wire_pin=b0c362bfa34fccb39913eb2fb23d9edac390689d7f76eec1a054da63b69745cc ;;
  smol) wire_pin=ca57b21488c8b737e8912e2bce66802d33d411bb2baf3606c37cbe6d15a3b255 ;;
  *) exit 64 ;;
esac
work="$root/work-$reviewer"
(
  cd "$root/program"
  sha256sum --check --status SHA256SUMS
)
module load pytorch/2.8.0
source /blue/uf-dsi/$USER/venvs/kam/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
fixed=(--wire "$work/wire.private.json" --wire-sha256 "$wire_pin" --protocol "$root/program/WITNESS_PROTOCOL.md" --reviewer "$reviewer" --model-root "$model_root")
case "$phase" in
  preflight)
    for source in "$parent/run-1" "$parent/run-2"; do
      printf '%s  %s\n' "$manifest_pin" "$source/manifest.safe.json" "$wire_pin" "$source/reviewer-$reviewer/wire.private.json" | sha256sum --check --status
    done
    install -m 600 "$parent/run-1/reviewer-$reviewer/wire.private.json" "$work/wire.private.json"
    python -BWerror "$root/program/fixture_witness.py"
    python -B "$root/program/review_worker.py" preflight "${fixed[@]}" --output "$work/preflight-$SLURM_JOB_ID.safe.json"
    ;;
  run)
    preflight_job=${5:?missing preflight job}
    [[ "$preflight_job" =~ ^[0-9]+$ && "$preflight_sha" =~ ^[a-f0-9]{64}$ ]]
    python -B "$root/program/review_worker.py" run "${fixed[@]}" --preflight "$work/preflight-$preflight_job.safe.json" --preflight-sha256 "$preflight_sha" --output "$work/review-$SLURM_JOB_ID"
    ;;
  *) exit 64 ;;
esac
