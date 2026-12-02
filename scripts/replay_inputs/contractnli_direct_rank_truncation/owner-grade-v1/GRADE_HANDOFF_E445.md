# E445 owner-local rank-width grade

This grader authenticates the separate development and test score receipts, original carrier and complete stable occurrence order, the sealed E430 and E433 predecessors, the five E433 weight hashes, and the exact 17-template fit token catalog. It checks both roles' numeric ranks, SVD diagnostic consistency, and portable top-five/logit reproduction before opening either owner key. It outputs aggregate JSON only.

The registered comparison is test rank 16 minus CPU rank 17 on the original 64 twin contracts and 46 unordered exact-template-pair clusters. Cluster resampling preserves original twin or endpoint weights. A separately seeded paired resample crosses five training seeds with the same template-pair cluster draws. The one-sided 95% fifth percentile must exceed −3 points for each of ordinary complete@5, strict reversal, and joint strict and both-complete@5. Average precision is reported separately. Development and ranks 8/4 are descriptive. The combined two-role portability gate uses exact ordered top-five agreements and the maximum score error, plus separate complete@5 and strict precision agreements on original E433 predictions. The aggregate distinguishes the within-CPU width decision from a portable comparison to original E433.

## Generated replay

Requires Python 3.11+ and NumPy.

```sh
shasum -a 256 -c E445_OWNER_GRADE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B fixture_grade_e445.py > generated-grade-replay.json
cmp GENERATED_GRADE_E445.safe.json generated-grade-replay.json
```

## Owner command

Prepare two JSON documents, one for each role, of file mode `0600`. Set each path value to its canonical absolute path. The field names below are exact. Digests come from the existing authorized records. `e433_rank_sha256` identifies the E433 parent rank receipt, `encoding_sha256` identifies the sealed E419 CPU encoding receipt used by the E445 scorer, and `score_receipt_sha256` identifies the selected E445 `score_dir/rank.safe.json`.

```json
{
  "role": "dev or test (use exact role value)",
  "source_aggregate": "/path/to/source-aggregate",
  "source_verifier": "/path/to/source-verifier",
  "e430_rank_receipt": "/path/to/e430-rank-receipt",
  "e430_rank_data": "/path/to/e430-rank-npz",
  "e433_rank_receipt": "/path/to/e433-rank-receipt",
  "e433_rank_data": "/path/to/e433-rank-npz",
  "e433_rank_sha256": "64 lowercase hex characters",
  "held_token_receipt": "/path/to/held-token-receipt",
  "held_tokens": "/path/to/held-tokens-npz",
  "owner_offsets": "/path/to/owner-offsets",
  "owner_key": "/path/to/owner-key",
  "score_dir": "/path/to/sealed-e445-score-directory",
  "encoding_sha256": "64 lowercase hex characters",
  "score_receipt_sha256": "64 lowercase hex characters"
}
```

The grade manifest hash and the blind scorer manifest hash are separate values. The output path must be unused and absolute.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B grade_e445.py --stage-sha256 "$GRADE_STAGE_SHA" --score-stage-sha256 "$SCORE_STAGE_SHA" \
  --e430-selection "$E430_SELECTION" --e433-selection-dir "$E433_SELECTION_DIR" \
  --e433-selection-sha256 "$E433_SELECTION_SHA" --fit-token-receipt "$FIT_TOKEN_RECEIPT" \
  --fit-tokens "$FIT_TOKENS" --dev-inputs "$DEV_INPUTS" --dev-inputs-sha256 "$DEV_INPUTS_SHA" \
  --test-inputs "$TEST_INPUTS" --test-inputs-sha256 "$TEST_INPUTS_SHA" --output "$NEW_SAFE_OUTPUT"
```

The grader prints the SHA-256 of the owner aggregate. Private input path values, labels, raw scores, and template and row identifiers are excluded from the output. The aggregate preserves separate gates so a portability failure leaves the internal CPU width comparison readable at its narrower scope.
