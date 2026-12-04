#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 2 || ( $2 != canary && $2 != full ) ]]; then
    printf 'Usage: %s STAGE {canary|full}\n' "$0" >&2
    exit 2
fi
phase=$2
cd -- "$1"
stage=$PWD
[[ -O . && $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256

module load pytorch/2.8.0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
shared=/blue/uf-dsi/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
prior=$shared/kam_live_token_even_development_v2
evidence=$shared/kam_hotpot_evidence_token_source_v2
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
cmp -s EVALUATOR.sha256 "$prior/EVALUATOR.sha256"
(cd "$work" && sha256sum -c --quiet "$stage/EVALUATOR.sha256")
export PYTHONPATH="$stage:$prior:$work:$model:$model/runtime:$model/repo"

seeds=(731201 731211 731221)
# Published even-route receipts bind the owner-only input for each fit.
reference_sha256=(
    9b3b9777e8f78e9c171d706099dc1ab3ae5220abdec3037122306caf564d7383
    ff3a4b2d025c4cea78ba6889c5a884d5ece843fc07ff55c1323e015ebe3bf3de
    48d83484e660da6db0ca5bcc64c48ab906e8661dfe83b439c7e7915e1bad0405
)
canary_file=weight-observation-canary-${seeds[0]}.safe.json
canary_manifest=CANARY.sha256
args=(
    --root "$model" --work "$work" --stage "$stage" --archive "$prior/outcomes.json.gz"
    --tags "$evidence/run-1/evidence-token-tags" --replay-tags "$evidence/run-2/evidence-token-tags"
)
if [[ $phase == canary ]]; then
    [[ -z ${SLURM_ARRAY_TASK_ID:-} && ! -e $canary_manifest && ! -L $canary_manifest ]]
    python -B fixture_fixed_support_read.py
    python -B fixture_native_write_observation.py
    python -B fixture_weight_observation.py
    python -B run_weight_observation.py "${args[@]}" --seed "${seeds[0]}" --canary \
        --even-reference "$prior/even-${seeds[0]}.private.json" --even-reference-sha256 "${reference_sha256[0]}"
    temporary=$(mktemp .weight-observation-canary.XXXXXX)
    trap 'rm -f -- "$temporary"' EXIT
    sha256sum "$canary_file" SOURCE.sha256 EVALUATOR.sha256 > "$temporary"
    ln -- "$temporary" "$canary_manifest"
    exit
fi

index=${SLURM_ARRAY_TASK_ID:?Missing array index}
[[ $index =~ ^[0-2]$ ]]
python -B - "$canary_file" "$canary_manifest" "${seeds[0]}" "${reference_sha256[0]}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

from run_weight_observation import (
    ARCHIVE_SHA256, ARMS, ENDPOINTS, FROZEN, LAYER, PROTOCOL_SHA256, SOURCE_MASK_SHA256, SOURCE_TAG_SHA256, STUDY,
)

canary, manifest, seed, reference = sys.argv[1:]
names = [canary, "SOURCE.sha256", "EVALUATOR.sha256"]
entries = [line.split() for line in Path(manifest).read_text().splitlines()]
if len(entries) != len(names) or any(len(entry) != 2 or entry[1] != name
                                     for name, entry in zip(names, entries, strict=True)):
    raise SystemExit("Invalid canary manifest")
payload = Path(canary).read_bytes()
for name, (commitment, _) in zip(names, entries, strict=True):
    contents = payload if name == canary else Path(name).read_bytes()
    if sha256(contents).hexdigest() != commitment:
        raise SystemExit("The accepted canary or its source has changed")
receipt = json.loads(payload)
required = {
    "study": STUDY, "phase": "fidelity_canary", "seed": int(seed), "layer": LAYER,
    "endpoint_ages": list(ENDPOINTS), "source_questions": 192, "source_presentations": 384,
    "observed_presentations_per_arm_age": 2, "source_archive_sha256": ARCHIVE_SHA256,
    "protocol_sha256": PROTOCOL_SHA256, "input_manifest_sha256": FROZEN.input_manifest,
    "source_tag_sha256": SOURCE_TAG_SHA256, "source_mask_sha256": SOURCE_MASK_SHA256,
    "prior_even_reference_sha256": reference, "stock_archive_margin_words_exact": True,
    "stock_and_odd_observed_answer_words_exact": True, "native_probability_read_projection_residual_anchors_exact": True,
    "same_native_key_and_value_words": True, "stable_support_crosses_exact": True,
}
if any(receipt.get(key) != value for key, value in required.items()):
    raise SystemExit("Canonical canary did not establish all required native checks")
widths, arms, job = receipt.get("canary_widths"), receipt.get("arms"), receipt.get("job")
if (type(widths) is not list or len(widths) != 2 or any(type(width) is not int for width in widths)
        or not 4 <= widths[0] < widths[1] or type(job) is not str or not job.isdigit()
        or type(arms) is not dict or set(arms) != set(ARMS)):
    raise SystemExit("Canary did not run the two native widths and both fits on HPG")
for arm, endpoints in arms.items():
    if set(endpoints) != set(map(str, ENDPOINTS)):
        raise SystemExit("Canary did not run both endpoint checkpoints")
    for checkpoint in endpoints.values():
        if (set(checkpoint) != {"adapter_sha256", "independent_odd_reference"}
                or checkpoint["independent_odd_reference"] is not (arm == "top4-silu")):
            raise SystemExit("Canary did not authenticate the endpoints without releasing observations")
PY
seed=${seeds[index]}
exec python -B run_weight_observation.py "${args[@]}" --seed "$seed" \
    --even-reference "$prior/even-$seed.private.json" --even-reference-sha256 "${reference_sha256[index]}"
