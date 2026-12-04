#!/bin/bash
set -euo pipefail
umask 077
stage=$SLURM_SUBMIT_DIR
root=/blue/uf-dsi/$USER/kam_maven_witness_review_v1
panel=/blue/uf-dsi/$USER/kam_maven_witness_seal_v1
manifest=9596dec134cd44cb5dc83c7be900d3b8dae54ec460c5310bf9f7a007172c8fd8
llama=64bd9ca407cbc77f44a1a2747a557a4fba4eec9c74d2a0085cd293afb4672ec6
smol=7ab1c39e25160da582d5ece314187b912fd88cad8bf9f6c4fef13e3176f00ac6
primary=8d9706075714e4ddf6524ae8dea2916cb4e4f2bf98b2d8c01c77fdbd3c4f79cd
(cd "$stage" && sha256sum --check --status SHA256SUMS)
for replication in 1 2; do
  source=$panel/run-$replication
  python3 -B "$stage/audit_options.py" --program "$root/program" --packet-root "$source" \
    --manifest "$source/manifest.safe.json" --manifest-sha256 "$manifest" \
    --llama-review "$root/work-llama/review-54129517" --llama-safe-sha256 "$llama" \
    --smol-review "$root/work-smol/review-54129518" --smol-safe-sha256 "$smol" \
    --official-aggregate "$root/aggregate-54129861.safe.json" --official-aggregate-sha256 "$primary" \
    --output "$stage/option-audit-$SLURM_JOB_ID-$replication.safe.json"
done
cmp --silent "$stage/option-audit-$SLURM_JOB_ID-1.safe.json" "$stage/option-audit-$SLURM_JOB_ID-2.safe.json"
