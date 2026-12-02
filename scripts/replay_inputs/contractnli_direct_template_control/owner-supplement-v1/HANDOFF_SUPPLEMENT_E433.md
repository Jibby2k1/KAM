# E433 owner supplement grader

Use the exact E433 sealed rank after the original E430 rank and both training locks have closed. Python 3.11 and NumPy suffice. Inference and original score release are complete before this grader.

```text
OPENBLAS_NUM_THREADS=1 python3.11 -B supplement_e433.py --stage-sha256 SUPPLEMENT_STAGE
  --role test
  --e430-selection E430_SELECTION_SAFE
  --e430-rank-receipt E430_RANK_SAFE --e430-rank-data E430_RANK_NPZ
  --e433-selection-dir E433_FIT_DIR --e433-selection-sha256 E433_FIT_PIN
  --e433-rank-receipt E433_RANK_SAFE --e433-rank-data E433_RANK_NPZ
  --e433-rank-sha256 E433_RANK_PIN
  --fit-token-receipt E430_FIT_TOKEN_SAFE --fit-tokens E430_FIT_TOKENS_NPZ
  --held-token-receipt E430_HELD_TOKEN_SAFE --held-tokens E430_HELD_TOKENS_NPZ
  --owner-offsets E430_HELD_PRIVATE_OFFSETS
  --source-aggregate ORIGINAL_SOURCE_SAFE --source-verifier ORIGINAL_SOURCE_VERIFIER
  --owner-key ORIGINAL_OWNER_KEY --output FRESH_ABSOLUTE_OUTPUT
```

Add `--e430-owner-aggregate E430_ORIGINAL_AGGREGATE --e430-owner-aggregate-sha256 E430_ORIGINAL_AGGREGATE_PIN` if the original owner grade safe aggregate is present. The two flags enter together. Role `dev` uses its own already sealed E430 rank and original 48-endpoint scope. Test uses 128 endpoints and 64 twins. The original E430 selections, rank JSON and rank NPZ hashes are compiled into this grader. Preserve mode 0700 on the E433 selection and checkpoint directories and mode 0600 on private score, state, token, offset and owner-key files. Output has mode 0600 and contains only safe aggregates.

The grader authenticates all five E433 beta artifacts and independently replays the ridge choice and matched training exposure. It derives the 17 fit template hashes from the exact original fit token arrays and compares them with the complete private template table. It derives the per-endpoint held groups from original ordered full token IDs. It checks complete stable rank and candidate-indptr parity, native FP32 archive promotion, and exact E430 FP64 frozen fallback for each unseen template row. A per-template powers-of-two audit checks inverse bits and stable ranks for all held rows. The archived unscaled scores supply the metrics. This score contract authenticates artifacts, stable ranks, temperatures and fallback. It does not rerun forward scoring.

Only after those checks and the original offset-map join does the grader open the owner key. It checks a one-to-one mapping between observed author hypothesis IDs and exact token templates and preserves the original twin and status scope. The optional parent report check independently reproduces the original true/hybrid sums for all four metrics. Original E430 historical conclusions remain immutable.

The output reports direct minus E430 true and direct minus E430 hybrid on strict both-exclusive reversal, original query-macro complete@5, strict-and-both-complete@5, and macro AP. Exact original author ties are retained. Template-pair clusters keep every document in each sampled unordered token pair. Twenty thousand common draws preserve original endpoint/document weights. A crossed five-seed resample, one-sided 95% bounds and an original document-cluster sensitivity are separate. Report observed seen/fallback counts, exact tie counts and all per-seed effects. The shared-template scope is conditional on the author catalog and observed paired templates.

Run `python3.11 -B fixture_supplement_e433.py` for generated end-to-end qualification. It demonstrates pre-key closure, exact native order and metric preservation, independent rational AP and expanded paired template-cluster/crossed intervals, exact fallback and native dtype refusals, and author-template alias refusal.
