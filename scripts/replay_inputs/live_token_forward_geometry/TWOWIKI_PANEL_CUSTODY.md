# Owner-only 2Wiki source preflight and handoff

Run these phases separately. The source preflight scores no model and writes one aggregate file. It replays the exact frozen original reservation ledger and render/null census, checks the three source-training corpora and the exact three fit-window schedules, and reports counts under the normalized source screen and a stricter whole-sentence token screen. Check those counts and freeze a separate selection lock before invoking the sealer.

## Coverage and decisions

Original component roots and stratum bits are built before render and exposure filtering. The original mixed component stays excluded. The normalized source policy removes a whole original component if any original admitted member matches its full normalized question, displayed body, or displayed title plus body within one authenticated training document. Empty normalized fields have no exact match and are counted in the receipt. Exact word normalization reproduces the maintained NFKC, casefold and word-regex policy. The three archived original corpus bytes are authenticated against independently published fit-audit digests. The project reservation ledgers admit the original population before this scan. They cover the recorded prior use, and base-model pretraining is outside this custody.

The separate token diagnostic searches every complete rendered selected gold, foil and null sentence as a contiguous sequence within one reconstructed issued window. It tries an ordinary standalone encoding and an explicit ASCII-space left boundary, deduplicating identical tokenizations. It does not count partial or approximate matches, appearances involving other tokenizer contexts, or occurrences that cross two issued training windows. It checks 6,144 windows of 513 terms including the target position. This whole-sentence diagnostic has no authority to exclude a family until a separate frozen lock chooses that policy. Source preflight includes range and authority counts plus an owner-keyed commitment over the exact candidate/component roster, token words and masks, and all hit decisions. It exports no private records.

The selected member uses the lowest SHA-256 of literal UTF-8 `kam-2wiki-unlinked-native-forward-v1:select:` followed by the exact publisher ID. The lexical ID breaks any exact hash tie. The rule uses all qualified pure survivors, gives each family one case and needs no blind labels. A separate 32-byte owner secret produces opaque worker case IDs and reverses the first presentation independently by case. Its label sheet preserves mask and correct option correspondence. Worker tokens still encode the original displayed text and remain private.

## Input authorities

- Source census driver `c06f3d0a499b96faf55b0caa5e943d7b26d089253afcb4f4a0601aa79e640778`, original source receipt `3c780b8abee53f7f61cc18731c2f0f2f844d97340b9704608e35d88d67f8626c`, and source prospect `65d0e18b928081afdbdc5f3f5a012a7cf72d4d95d08b002488d28ab047a6d6db`. The driver re-authenticates publisher files, historical source receipt, old and supplement ledgers and its exact compatibility files.
- HPG render implementation `5cec4ea5c33ba47516bcaabd1fe112f5e7e2aa27373e0db1bde3781519c62b99`, corrected renderer `f887d04cb4eeb3c241c3327d4029d1217cc61f5c5317d2467949f47b5091865e`, render receipt `4cb98729a1d682541661cf74d511650683d42b08067e77a66c5bd3d0eafbc41d`, render protocol `76eb50ec676731e7aac79023e503abf76d4f1d795dfea2fc3dc79f3607921541`. Keep its exact `development_spans.py` alongside `render_null.py` and make its unchanged repository helpers available. The required tokenizer and configuration pins are authenticated by the render implementation.
- Precision protocol `e585d8c98b7ad40879d6a4f84dbb493bdc9c8188d7b9d5ba0f950eb148dac9bf`, archive null receipt `d6c2d25fea737ffd6cca11e252094cda2f18962e43e78652741e279b43deb4a9`. The frozen archive requires eight final unlinked families under the 0.25 pp inflated calculation.
- Fit layout source `2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131`, exact fit authority `e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477`, training JSON `adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b`, token manifest `e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90`. Fit reconstruction authenticates each archive fit receipt, identities, checkpoints and schedule before scanning old tokens.

## Owner launch

Use the original PyTorch 2.8.0 module, project Python 3.11 venv, PyArrow, pinned Transformers and offline tokenizer. Set `PYTHONHASHSEED=0`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false` and limit CPU libraries as in the render job. Authenticate the new stage code using its submitted manifest independently of this README. Run the generated fixture with the pinned tokenizer before preflight. Substitute the exact verified render-stage directory for `render`, the verified source-checkout path containing the original compatibility helpers for `repo`, and the earlier staged fit authority directory for `fit_stage`. Stage the audited safe archive null result, both protocols and the fit layout source if needed.

```bash
umask 077
runtime="/blue/uf-dsi/$USER"
base="/blue/bala1s/$USER"
source_stage="$runtime/kam_twowiki_forward_source_v1"
past_source="$runtime/kam_cross_source_2wiki_publisher_v2"
fit_root="$base/kam_llama3_factorial_v1"
fit_work="$base/kam_live_token_factorial_nov28_v1"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1

python -B fixture_panel.py --native "$render/render_null.py" "$repo" "$fit_root/model"

# Create this once in a separately owner-only directory. Reuse identical bytes for independent replicas.
python - "$secret" <<'PY'
import os
from pathlib import Path
import sys
with Path(sys.argv[1]).open("xb") as handle:
    handle.write(os.urandom(32))
PY

common=(
  --precision-protocol "$stage/TWOWIKI_PRECISION_PROTOCOL.md"
  --archive-null "$stage/development-null-calibration.safe.json"
  --render-runner "$render/run_render_capacity.py"
  --render-receipt "$render/2wiki-forward-render-capacity.safe.json"
  --render-protocol "$render/TWOWIKI_RENDER_PROTOCOL.md"
  --source-receipt "$source_stage/2wiki-forward-source-capacity.safe.json"
  --source-driver "$source_stage/source_capacity.py"
  --source-protocol "$source_stage/TWOWIKI_SOURCE_PROTOCOL.md"
  --repo "$repo"
  --train "$past_source/2wiki-train.parquet"
  --dev "$base/kam_nonlinear_natural/cross_dataset_wikipedia_v1/twowiki.parquet"
  --old-receipt "$past_source/qualification.safe.json"
  --old-reservations "$source_stage/old-reservations.private.json"
  --supplement "$source_stage/supplement-reservations.private.json"
  --renderer "$render/render_null.py"
  --tokenizer-dir "$fit_root/model"
  --fit-helper "$stage/fit_probe_layout.py"
  --fit-root "$fit_root" --fit-work "$fit_work"
  --fit-authority "$fit_stage/fit-authority.json"
  --opaque-key "$secret"
)

mkdir -m 700 "$preflight_out"
python -B seal_panel.py preflight "${common[@]}" --out "$preflight_out"
sha256sum "$preflight_out/source-preflight.safe.json"

# Separate authorized invocation after verifying the aggregate and selection lock.
mkdir -m 700 "$handoff_out"
python -B seal_panel.py seal "${common[@]}" --out "$handoff_out" \
  --preflight "$preflight_out/source-preflight.safe.json" --preflight-sha256 "$approved_preflight_sha256" \
  --selection-lock "$approved_lock" --selection-lock-sha256 "$approved_lock_sha256"
sha256sum "$handoff_out/handoff.safe.json"
```

The lock has the exact six keys `study` (value `kam-2wiki-native-forward-selection-lock-v1`), `preflight_sha256`, `precision_protocol_sha256`, `selection_sha_domain` (value `kam-2wiki-unlinked-native-forward-v1:select:`), `minimum_unlinked` and `exclusion_policy`. The implemented policies are `exclude_full_normalized_corpus_hits` and `exclude_full_normalized_corpus_or_whole_issued_sentence_hits`. The lock must use the independent empirically verified minimum. It cannot substitute a different source audit. Use an empty output directory for sealer. Only the signed `handoff.safe.json` is a complete release.

The worker file contains exact mirrored token tapes with opaque IDs and option token IDs 32/33. It has no cohort, family, true order, native source ID or support masks. The separately held owner file binds the exact blind tape and carries the per-case cohort, opaque component, correct zero-based option and exact per-mirror gold, foil and null key offsets. A new independent in-place inference authorization remains a downstream step.
