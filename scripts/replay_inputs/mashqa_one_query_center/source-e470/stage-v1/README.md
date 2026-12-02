# E470 · Stock E451 scoring on the E466 blind original-training role

E470 consumes all 1,544 one-question rows and 58,904 original sentence occurrences under `unused-train-assessment`. The rows are the exact E466 HMAC-sorted blind order. Original fit and tuning weights stay fixed. E470 does not support publisher official-test evaluation or owner grading.

## Generated replay

Use Python 3.11 or newer with NumPy and PyTorch. The fixture creates five ragged rows with two exact repeated inventories at nonadjacent positions, reorders all rows, builds synthetic token/feature arrays, reopens 15 generated selected checkpoint arrays through E451’s original verifier and compares all 18 rank rows to unchanged E451 on CPU. It also independently replays per-row stable ordering and rejects owner fields, wrong source roles, changed pins and mismatched offsets. The fixture performs no native scoring or model fitting.

```sh
shasum -a 256 -c E470_STAGE.sha256
python -B fixture_e470.py | cmp - GENERATED_E470.safe.json
```

## Owner lexical preparation

Use the already sealed E466 `materialization.safe.json`, blind text `blind/reader.private.json` and E466 token directory. No PyTorch, embeddings or owner keys are needed. The owner command writes FP64 `lexical.private.npz` with `scores` and int64 `candidate_indptr`, plus `lexical-receipt.safe.json`. The command prints the receipt digest. All private inputs must be mode 0600 and directories with extracted artifact files must be mode 0700. Use fresh output directories and canonical absolute paths.

```sh
python -B lexical_e470.py --stage-sha256 "$E470_STAGE" \
  --materialization "$E466_MATERIALIZATION" --blind "$E466_BLIND" \
  --tokens "$E466_TOKENS" --output "$LEXICAL_OUT"
```

The original E451/E441 BM25 kernel is unchanged. Ordered blind row widths must equal the authenticated token offsets. This command reads the E466 receipt only for its source and blind shape bindings and cannot receive a pair or support key.

## Blind stock ranks

The numeric rank process reads the E450 `handoff.safe.json`, original E451 `selection.safe.json` and its exact 15 checkpoints, numeric E466 tokens and frozen E419 features, and the newly sealed lexical directory. It does not read the blind text carrier or E466 owner files. Use the original E451 fit device type with one authorized visible CUDA device. The original safe receipts and all upstream SHA-256s are already pinned in code. No selection override is provided.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B rank_e470.py --stage-sha256 "$E470_STAGE" \
  --e450-handoff "$E450_HANDOFF" --selection "$E451_SELECTION" \
  --tokens "$E466_TOKENS" --features "$E466_FEATURES" \
  --lexical "$LEXICAL_OUT" --lexical-sha256 "$E470_LEXICAL_SHA" \
  --device cuda --output "$RANK_OUT"
```

`ranking.private.npz` contains `scores: float64[18,58904]`, `ranked_ordinals: int32[18,58904]` in each row’s local 0-based candidate coordinates, and `candidate_indptr: int64[1545]`. `rank.safe.json` uses study `kam-mashqa-e470-unused-train-stock-ranked-v1`. The receipt authenticates the archive, original E451 selection and checkpoint roster, upstream stages, input receipts and bytes, roles, device, runtime and exact arm order. The three fixed arms precede the five `true`, five `permuted` and five `query_blind` arms. The owner must explicitly join private pair ordinals only after ranking is sealed. The score stage neither requires nor reconstructs adjacent pairs.
