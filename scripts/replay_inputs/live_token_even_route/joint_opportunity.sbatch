#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# == 2 && ( $2 == canary || $2 == full ) ]]
cd -- "$1"
stage=$PWD
phase=$2
[[ -O . && $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

shared=/blue/uf-dsi/$USER
base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
weight=$shared/kam_hotpot_weight_observation_v1
prior=$shared/kam_live_token_even_development_v2
evidence=$shared/kam_hotpot_evidence_token_source_v2
printf '%s  %s\n' a1147577c07ddcbda44438a0491ad7f6bb7cf057b3a0743c2e5b0cc889f1d61e "$weight/SOURCE.sha256" | sha256sum -c --quiet
(cd "$weight" && sha256sum -c --quiet SOURCE.sha256 CANARY.sha256)
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
cmp -s "$weight/EVALUATOR.sha256" "$prior/EVALUATOR.sha256"
(cd "$work" && sha256sum -c --quiet "$weight/EVALUATOR.sha256")
export PYTHONPATH="$stage:$weight:$prior:$work:$model:$model/runtime:$model/repo"

seeds=(731201 731211 731221)
prior_sha=(
    9b3b9777e8f78e9c171d706099dc1ab3ae5220abdec3037122306caf564d7383
    ff3a4b2d025c4cea78ba6889c5a884d5ece843fc07ff55c1323e015ebe3bf3de
    48d83484e660da6db0ca5bcc64c48ab906e8661dfe83b439c7e7915e1bad0405
)
weight_sha=(
    698765f84ef2bb13db8d9892aaf1eea59074477bf9453d1bf3c7cd20f319cc47
    456f84efc823bd740597f04baef0ddd6778ebbccb12cf5cdfcd0ea8014e78eb0
    2fa5276108bc57c2d5d87d426e9660d61a7c4b3dab4e72145e1e1b3c05c5b6eb
)
canary=joint-opportunity-canary-${seeds[0]}.safe.json
if [[ $phase == canary ]]; then
    [[ -z ${SLURM_ARRAY_TASK_ID:-} && ! -e CANARY.sha256 ]]
    python -B fixture_joint_opportunity.py
    index=0
    flags=(--canary)
else
    index=${SLURM_ARRAY_TASK_ID:?Missing array index}
    [[ $index =~ ^[0-2]$ ]]
    sha256sum -c --quiet CANARY.sha256
    python -B - "$canary" <<'PY'
import json
from pathlib import Path
import sys

from run_joint_opportunity import PROTOCOL_SHA256, STUDY

canary = json.loads(Path(sys.argv[1]).read_bytes())
expected = {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "phase": "fidelity_canary",
            "seed": 731201, "tested_presentations": 2, "distinct_widths_checked": True,
            "stock_and_odd_replay_words_exact": True, "native_local_read_and_residual_anchors_exact": True,
            "stable_odd_moving_stock_head_words_exact": True, "unchanged_head_and_earlier_row_words_exact": True,
            "candidate_forwarded_downstream": False, "new_answer_effects_scored": False}
if any(type(canary.get(name)) is not type(value) or canary[name] != value for name, value in expected.items()):
    raise ValueError("joint eligibility canary did not establish both native replay widths")
PY
    flags=()
fi

seed=${seeds[index]}
python -B run_joint_opportunity.py --stage "$stage" --root "$model" --work "$work" \
    --archive "$prior/outcomes.json.gz" --tags "$evidence/run-1/evidence-token-tags" \
    --replay-tags "$evidence/run-2/evidence-token-tags" --seed "$seed" \
    --even-reference "$prior/even-$seed.private.json" --even-reference-sha256 "${prior_sha[index]}" \
    --weight-reference "$weight/weight-observation-$seed.safe.json" --weight-reference-sha256 "${weight_sha[index]}" \
    --protocol JOINT_OPPORTUNITY_PROTOCOL.md \
    --protocol-sha256 b77f8f24ea0847debb9ce61882ed12d4b0f40aafb6fa4139b345b66e0867c56e "${flags[@]}"
if [[ $phase == canary ]]; then
    sha256sum "$canary" SOURCE.sha256 > CANARY.sha256
    sha256sum CANARY.sha256
fi
