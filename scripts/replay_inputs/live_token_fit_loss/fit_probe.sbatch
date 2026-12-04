#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# == 2 ]]
cd -- "$1"
stage=$PWD
phase=$2
[[ -O . && $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

archive_root=/blue/bala1s/$USER
work=$archive_root/kam_live_token_factorial_nov28_v1
model=$archive_root/kam_llama3_factorial_v1
evaluator=/blue/uf-dsi/$USER/kam_hotpot_weight_observation_v1/EVALUATOR.sha256
printf '%s  %s\n' a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$evaluator" | sha256sum -c --quiet
(cd "$work" && sha256sum -c --quiet "$evaluator")
export PYTHONPATH="$stage:$work:$model:$model/runtime:$model/repo"
seeds=(731201 731211 731221)
canary=fit-probe-canary-${seeds[0]}.safe.json

case "$phase" in
    layout)
        [[ -z ${SLURM_ARRAY_TASK_ID:-} && ! -e PROBE_LAYOUT.sha256 ]]
        python -B fixture_fit_probe_layout.py
        python -B fixture_fit_probe.py
        python -B - "$model" "$work" <<'PY'
import json
from pathlib import Path
import sys

from fit_probe_layout import ROLES, ROLE_BATCHES, SEEDS, canonical, load_probe

root, work = map(Path, sys.argv[1:])
pins = {}
for seed in SEEDS:
    probe = load_probe(root, work, Path("fit-authority.json"), seed)
    if any(probe.roles[role].shape != (ROLE_BATCHES, 8, 513) for role in ROLES):
        raise ValueError("the registered probe roles are incomplete")
    pins[str(seed)] = probe.pins
with Path("fit-probe-layout.safe.json").open("xb") as out:
    out.write(canonical({"study": "kam-live-token-fixed-fit-probe-layout-v1", "fit_pins": pins,
                         "retained_batches_per_role": ROLE_BATCHES, "model_scores_computed": False}))
PY
        sha256sum fit-probe-layout.safe.json SOURCE.sha256 > PROBE_LAYOUT.sha256
        sha256sum PROBE_LAYOUT.sha256
        exit
        ;;
    canary)
        [[ -z ${SLURM_ARRAY_TASK_ID:-} && ! -e CANARY.sha256 ]]
        ;;
    full)
        task_id=${SLURM_ARRAY_TASK_ID:?Missing paired-fit array index}
        [[ $task_id =~ ^[0-2]$ ]]
        sha256sum -c --quiet CANARY.sha256
        ;;
    *) exit 2 ;;
esac

sha256sum -c --quiet PROBE_LAYOUT.sha256
python -B - "$phase" "$canary" <<'PY'
import json
from pathlib import Path
import sys

from fit_probe_layout import ROLE_BATCHES, SEEDS

phase, canary_file = sys.argv[1:]
layout = json.loads(Path("fit-probe-layout.safe.json").read_bytes())
if (layout["study"] != "kam-live-token-fixed-fit-probe-layout-v1"
        or set(layout["fit_pins"]) != set(map(str, SEEDS))
        or layout["retained_batches_per_role"] != ROLE_BATCHES
        or layout["model_scores_computed"] is not False):
    raise ValueError("invalid verified training layout")
if phase == "full":
    canary = json.loads(Path(canary_file).read_bytes())
    if (canary["phase"] != "canary" or canary["seed"] != SEEDS[0] or canary["roles"] is not None
            or canary["pins"] != layout["fit_pins"][str(SEEDS[0])]
            or canary["loss_words_exact"] is not True or canary["adapter_weights_exact"] is not True):
        raise ValueError("training probe canary did not reproduce the approved layout and native loss words")
PY

args=(--root "$model" --work "$work" --authority "$stage/fit-authority.json" --layout "$stage/fit-probe-layout.safe.json")
if [[ $phase == canary ]]; then
    python -B run_fit_probe.py "${args[@]}" --seed "${seeds[0]}" --out "$canary" --canary
    sha256sum "$canary" PROBE_LAYOUT.sha256 > CANARY.sha256
    sha256sum CANARY.sha256
else
    seed=${seeds[task_id]}
    exec python -B run_fit_probe.py "${args[@]}" --seed "$seed" --out "fit-probe-$seed.safe.json"
fi
