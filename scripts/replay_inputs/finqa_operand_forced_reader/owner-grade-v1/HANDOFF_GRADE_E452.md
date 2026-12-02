# E452 matched owner grade

This stage replays both the exact original E447 release and E452 side by side with their shared blind input, model receipt and preflight. It authenticates both releases fully before the owner key. It grades E452 on the same denominator and thresholds and computes forced-minus-E447 paired report-component intervals for the same exact arithmetic outcomes. The unchanged cohort has 230 triplets, 148 conservative groups and no independent validation split. The grade is reported as a post hoc diagnostic on this cohort.

Use Python 3.11+ with the original NumPy, SymPy and tqdm evaluation environment. Private input files should have mode 0600 and use canonical absolute paths. The output must be a new file.

```sh
python3 -B grade_e452.py --grade-stage-sha256 "$GRADE_STAGE_SHA" \
  --qualification-safe "$E434_QUALIFICATION" --packet-safe "$E434_PACKET" \
  --blind-input "$E434_BLIND_INPUT" --owner-key "$E434_OWNER_KEY" \
  --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" --author-code "$FINQA_EVALUATOR" \
  --preflight-safe "$E447_PREFLIGHT" \
  --preflight-sha256 38bf2484a13a89b8798f0d6ade4a87f0a69e9c5d211e13dc1f146ff3aa9362b8 \
  --model-receipt-sha256 94da0b0d9549733d577ae5c32eaf89700cd6c22790233ebf45e2746280201843 \
  --baseline-receipt "$E447_PREDICTION_RECEIPT" --baseline-predictions "$E447_PRIVATE_PREDICTIONS" \
  --baseline-receipt-sha256 8c96217c1b178b70cb1dc80958a9a638937fd64fda5b0626e626686a81c21563 \
  --forced-receipt "$E452_PREDICTION_RECEIPT" --forced-predictions "$E452_PRIVATE_PREDICTIONS" \
  --forced-receipt-sha256 "$E452_PREDICTION_RECEIPT_SHA" --output "$NEW_OWNER_AGGREGATE"
```

Optional flags are `--reader-job-id` and either both `--e429-source-safe` and `--e429-exposure` or neither. The grader prints only the output digest or a fixed failure reason. The exact private E447 prediction hash is pinned independently of its receipt. Both releases must report the same runtime, full source roster, batches and checked inference configuration. No row strings or identifiers are emitted.

```sh
shasum -a 256 -c E452_OWNER_GRADE.sha256
python3 -B fixture_grade_e452.py --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --author-code "$FINQA_EVALUATOR" | cmp - GENERATED_GRADE_E452.safe.json
```
