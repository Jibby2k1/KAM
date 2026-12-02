# E446 MultiRC full-matrix ranking

This package fits a full shared bilinear matrix on the original frozen E441 MultiRC features and original publisher-training roles. It adds the residual to the same stock cosine. The owner grader compares it with original E441 rank-16 and tuned cosine–BM25 scores, and with five position-bin label nulls. Fit and select without any assessment rows. Only the owner grader joins sealed ranks to assessment support.

## Convex fit and numerical certificate

For each query, the loss is log-sum-exp of the candidate logits minus the arithmetic mean of its positive logits. This is convex in the full matrix because the logits are affine. The ridge penalty makes the objective λ-strongly convex. At a matrix with gradient (g\), completing the square in the strong-convexity lower model gives a suboptimality upper bound `||g||²/(2λ)`. The program checks the bound using an independent per-list objective and gradient calculation. It records actual evaluations, objective descent and the selected matrix spectrum. The numerical certificate concerns the specified ridge objective. It leaves the effect of rank restriction, training budget and choice of regularization on retrieval separate.

## Generated replay

Use Python 3.11, NumPy, SciPy and PyTorch. Run on CPU with one BLAS thread. The package has no native examples, labels, weights or scores.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c E446_STAGE.sha256
python -B fixture_e446.py > generated-replay.json
cmp GENERATED_E446.safe.json generated-replay.json
```

## Owner-local execution

Supply canonical absolute paths and fresh mode-0700 output directories. `STAGE_SHA` is the SHA-256 of `E446_STAGE.sha256`. `E441_SELECTION` is the original CPU `selection.safe.json` file. The E437 roles and numeric receipt files are the original E441 inputs. Retain all files with existing custody.

```sh
python -B stage_e446.py fit --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --output "$SELECTED" \
  --e441-selection "$E441_SELECTION" --e441-selection-sha256 "$E441_SELECTION_SHA" \
  --fit-tokens "$FIT_TOKENS" --fit-token-sha256 "$FIT_TOKEN_SHA" \
  --fit-features "$FIT_FEATURES" --fit-encoding-sha256 "$FIT_ENCODING_SHA" \
  --fit-lexical "$FIT_LEXICAL" --fit-lexical-sha256 "$FIT_LEXICAL_SHA" --fit-labels "$FIT_SUPPORT" \
  --tuning-tokens "$TUNE_TOKENS" --tuning-token-sha256 "$TUNE_TOKEN_SHA" \
  --tuning-features "$TUNE_FEATURES" --tuning-encoding-sha256 "$TUNE_ENCODING_SHA" \
  --tuning-lexical "$TUNE_LEXICAL" --tuning-lexical-sha256 "$TUNE_LEXICAL_SHA" --tuning-labels "$TUNE_SUPPORT"
```

An unsuccessful optimization certificate produces a safe selection receipt with no weights. Rank is available only when the complete certificate passes. Set `ROLE` to `official-development` or `official-test`. Use the corresponding sealed original E441 rank directory and its `rank.safe.json` hash. `SELECTED_SHA` is the SHA-256 of the E446 selection receipt returned by `fit`.

```sh
python -B stage_e446.py rank --role "$ROLE" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --output "$RANK_OUT" \
  --e441-selection "$E441_SELECTION" --e441-selection-sha256 "$E441_SELECTION_SHA" \
  --selection "$SELECTED" --selection-sha256 "$SELECTED_SHA" \
  --parent-rank "$E441_RANK" --parent-rank-sha256 "$E441_RANK_SHA" \
  --target-tokens "$TOKEN_DIR" --target-token-sha256 "$TOKEN_SHA" \
  --target-features "$FEATURE_DIR" --target-encoding-sha256 "$ENCODING_SHA" \
  --target-lexical "$LEXICAL_DIR" --target-lexical-sha256 "$LEXICAL_SHA"
```

Run grade separately with `--scope dev`, `--scope test`, or `--scope pooled`, providing only the applicable roles. `DEV_RANK` is the E446 rank folder. `DEV_PARENT` is the E441 rank folder. Support and twin paths refer to the original E437 owner outputs.

```sh
python -B grade_e446.py --scope pooled --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --output "$AGGREGATE_OUT" \
  --e441-selection "$E441_SELECTION" --e441-selection-sha256 "$E441_SELECTION_SHA" \
  --selection "$SELECTED" --selection-sha256 "$SELECTED_SHA" \
  --dev-rank "$DEV_RANK" --dev-rank-sha256 "$DEV_RANK_SHA" \
  --dev-parent-rank "$DEV_PARENT" --dev-parent-rank-sha256 "$DEV_PARENT_SHA" \
  --dev-labels "$DEV_SUPPORT" --dev-twins "$DEV_TWINS" --dev-tokens "$DEV_TOKENS" \
  --test-rank "$TEST_RANK" --test-rank-sha256 "$TEST_RANK_SHA" \
  --test-parent-rank "$TEST_PARENT" --test-parent-rank-sha256 "$TEST_PARENT_SHA" \
  --test-labels "$TEST_SUPPORT" --test-twins "$TEST_TWINS" --test-tokens "$TEST_TOKENS"
```

The safe output is `aggregate.safe.json`. Raw candidate scores, author support, candidate ordinals, row IDs and learned matrices stay under owner custody. The original 79-component test misses the 80-component gate. The pooled and practical comparison decisions remain exploratory.
