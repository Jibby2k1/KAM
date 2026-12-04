#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# -lt 4 || $# -gt 6 ]]; then
    printf 'Usage: %s STAGE ARRAY_ID ACCOUNT {seal|grade} [MANIFEST_SHA256 SOURCE_SHA256]\n' "$0" >&2
    exit 2
fi
stage=$(cd "$1" && pwd -P)
worker_array=$2
account=$3
phase=$4
[[ "$worker_array" =~ ^[1-9][0-9]*$ ]]
case "$account" in uf-dsi|uf-sps|joel.harley) ;; *) exit 2 ;; esac
cd "$stage"
[[ -O . && $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 OWNER.sha256
[[ $(sha256sum BATCH_AMENDMENT.md | cut -d ' ' -f1) == db14702d937b600e7702c9bfd6e151494e90393a1d5371bfc7f3851ac708f83e ]]

runtime=/blue/uf-dsi/$USER
archive=$runtime/kam_e314_ropes_dev_20261202_v1
e314=$archive/stage-v2
evaluator=$archive/scorer-only-v2/author-evaluate-ropes.py
[[ $(sha256sum "$e314/E314_STAGE.sha256" | cut -d ' ' -f1) == e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe ]]
(cd "$e314" && sha256sum -c --quiet E314_STAGE.sha256)
[[ $(sha256sum "$evaluator" | cut -d ' ' -f1) == defc2b6fd711bf00e8757d38f516ab553d930322565bb6449e8ea9ffb9465a97 ]]

jobs=()
accounting=$(sacct --allocations --noheader --parsable2 -j "$worker_array" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical charged state code; do
    if [[ "$logical" =~ ^${worker_array}_([0-6])$ ]]; then
        index=${BASH_REMATCH[1]}
        [[ "$raw" =~ ^[1-9][0-9]*$ && "$charged" == "$account" && "$state" == COMPLETED && "$code" == 0:0 ]] || exit 2
        [[ -z ${jobs[index]+defined} ]] || exit 2
        jobs[index]=$raw
    fi
done <<< "$accounting"
[[ ${#jobs[@]} == 7 ]]

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONPATH="$e314"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

models=$(python -B - <<'PY'
from common_e314 import assignments, model_key, plan

for triple in assignments(plan()):
    print(model_key(triple))
PY
)
keys=()
while IFS= read -r key; do
    [[ -n $key ]] || exit 2
    keys+=("$key")
done <<< "$models"
[[ ${#keys[@]} == 7 ]]
work=$stage/work
source_receipt=$stage/inference/source-receipt.json
manifest=$stage/contrast-outputs.sha256.json
case "$phase" in
    seal)
        [[ $# == 4 && ! -e $manifest && ! -e $stage/owner ]]
        bindings=()
        for i in "${!keys[@]}"; do bindings+=("${keys[i]}=${jobs[i]}"); done
        python -B - "$work" "$source_receipt" "$manifest" "${bindings[@]}" <<'PY'
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

work, source, manifest = map(Path, sys.argv[1:4])
study = "kam-ropes-author-contrast-standard-v1"
protocol = "d504dd2898d18707935b3196c992be3e772604f6b538aa9f2a38f4f5392f225e"
amendment = "db14702d937b600e7702c9bfd6e151494e90393a1d5371bfc7f3851ac708f83e"

def seal(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing ordinary output artifact")
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()

source_sha = seal(source)
models = {}
for binding in sys.argv[4:]:
    key, job = binding.split("=")
    models[key] = {"job_id": job, **{name.replace("-", "_") + "_sha256": seal(work / key / (name + ".json"))
                                    for name in ("terminal", "predictions", "timing-admission")}}
if len(models) != 7 or len({model["job_id"] for model in models.values()}) != 7:
    raise ValueError("seven distinct worker jobs are required")
result = {"study": study, "protocol_sha256": protocol, "batch_amendment_sha256": amendment,
          "source_receipt_sha256": source_sha, "models": models}
with manifest.open("x") as handle:
    handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
PY
        sha256sum "$manifest" "$source_receipt"
        ;;
    grade)
        [[ $# == 6 ]]
        manifest_sha=$5
        source_sha=$6
        [[ "$manifest_sha" =~ ^[a-f0-9]{64}$ && "$source_sha" =~ ^[a-f0-9]{64}$ ]]
        flags=()
        for i in "${!keys[@]}"; do flags+=(--job "${keys[i]}=${jobs[i]}"); done
        python -B grade_standard_contrast.py --e314-stage "$e314" --work "$work" \
            --source "$source_receipt" --source-pin "$source_sha" --gold "$stage/owner/gold.json" \
            --author "$evaluator" --out "$stage/ropes-standard-contrast.safe.json" \
            --manifest "$manifest" --manifest-pin "$manifest_sha" --batch-amendment "$stage/BATCH_AMENDMENT.md" "${flags[@]}"
        sha256sum "$stage/ropes-standard-contrast.safe.json"
        ;;
    *) exit 2 ;;
esac
