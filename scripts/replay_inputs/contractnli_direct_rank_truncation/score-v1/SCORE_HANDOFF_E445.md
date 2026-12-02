# E445 blind rank-truncation scores

The scorer rechecks the exact E430 source and verifier, original E430 rank and selection, and E433 selection, five state hashes, rank and original occurrence order. It recovers exact query-template membership by hashing originally observed query token arrays. It checks the seal of the owner-local CPU E419 re-encode before loading the numerical features. It reads no support key, author row map or owner labels. The caller supplies pinned previously authorized source and rank files. There is no training or calibration.

## Generated replay

Use NumPy on CPU. The fixtures read no native source. Keep the runtime at one BLAS thread for reproducible CPU SVD.

```sh
shasum -a 256 -c E445_SCORE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_e445.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_score_e445.py > generated-replay.json
cmp GENERATED_SCORE_E445.safe.json generated-replay.json
```

## Owner-local scoring

Supply canonical absolute source paths and a fresh owner output directory. Use `dev` or `test` as the CLI role. The receipt uses `official-development` or `official-test`. The E430 source, verifier, rank and selection use their original source pins. E433 selection and rank pins come from the original owner receipt. `ENCODING` names the existing stock E419 CPU output containing `encoding.safe.json` and `features.private.npz`. The rank output prints the SHA-256 of `rank.safe.json` for the independent grade.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B score_e445.py \
  --role "$ROLE" --stage-sha256 "$SCORE_STAGE_SHA" \
  --source-aggregate "$SOURCE_AGGREGATE" --source-verifier "$SOURCE_VERIFIER" \
  --e430-selection "$E430_SELECTION" --e430-rank-receipt "$E430_RANK_RECEIPT" \
  --e430-rank-data "$E430_RANK_DATA" --e433-selection-dir "$E433_SELECTION" \
  --e433-selection-sha256 "$E433_SELECTION_SHA" --e433-rank-receipt "$E433_RANK_RECEIPT" \
  --e433-rank-sha256 "$E433_RANK_SHA" --e433-rank-data "$E433_RANK_DATA" \
  --fit-token-receipt "$FIT_TOKEN_RECEIPT" --fit-tokens "$FIT_TOKENS" \
  --held-token-receipt "$HELD_TOKEN_RECEIPT" --held-tokens "$HELD_TOKENS" \
  --encoding "$ENCODING" --encoding-sha256 "$ENCODING_SHA" --output "$NEW_SCORE_DIR"
```

Pass `SCORE_STAGE_SHA` as the digest of this score package's `E445_SCORE.sha256`, separate from any grader manifest. The sealed private numerical archive `ranking.private.npz` has `scores` as FP64 and `ranked_ordinals` as int32 at `[width, fitted seed, original candidate occurrence]`, plus int64 `candidate_indptr`. The companion receipt records exact widths `[17,16,8,4]`, five original seeds, portability counts and singular-value, coefficient movement, and bounded change measurements. A list's original ordinal breaks exact stored score ties. Portability records the per-role top-five numerator and denominator and max raw difference. The owner grade combines both roles' rank portability and independently verifies selected decisions before treating the CPU reconstruction as comparable to the original. The exact original E433 held score streams remain separate from this CPU re-encode.
