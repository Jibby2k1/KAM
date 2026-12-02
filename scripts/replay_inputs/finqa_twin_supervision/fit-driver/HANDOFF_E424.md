# E424 FinQA training and blind ranking

This source stage takes the E419 frozen numeric carrier and E424 owner support ordinals. Use trusted operator-provided expected SHA-256 pins for every receipt, the source manifest, and the issued selection before blind ranking. The three required roles are fixed to 3,021 fit queries with 93,454 candidates, 449 tuning queries with 13,197 candidates, and 883 blind official development queries with 26,834 candidates. Fit and tuning have 433 and 78 whole source components respectively. The sole write locations are operator-selected fresh canonical absolute output paths.

Each role bundle is an exact, owner mode 0700 directory containing `token-receipt.safe.json`, `tokens.private.npz`, `encoding.safe.json`, and `features.private.npz`. Fit and tuning also contain `owner-labels.safe.json` and `role-labels.private.jsonl`. The role arrays and assignments must be regular owner mode 0600 files. Receipt files may have mode 0600 or 0644. An extra file in any bundle stops admission. Use a separate owner-only directory for each role, with the author source and owner artifacts elsewhere.

## Generated qualification

Run `PYTHONDONTWRITEBYTECODE=1 python fixture_e424.py`. It imports NumPy and PyTorch and uses the actual array reader, learner, seal authentication and ranking writer on independent synthetic roles. The recorded CPU fixture recovered all support sets in both true seeds, versus zero for frozen cosine on the 14 synthetic evaluation queries. It checked type-stratified arity, same-platform deterministic byte replay, stable ties using a second implementation, exact repeated query-blind scores and refusal of forged or extra artifacts. This measurement applies to the generated exercise. Use the same command with `--device cuda` to qualify the intended GPU before fitting.

## Preflight and fit

Use these common fit/tuning options for both script invocations.

```text
--stage-sha256 STAGE
--fit-bundle FIT --fit-token-receipt-sha256 FIT_TOKEN
--fit-encoding-sha256 FIT_ENCODING --fit-label-receipt-sha256 FIT_LABEL
--tuning-bundle TUNING --tuning-token-receipt-sha256 TUNE_TOKEN
--tuning-encoding-sha256 TUNE_ENCODING --tuning-label-receipt-sha256 TUNE_LABEL
```

Run `python preflight_finqa_e424.py` with the common options to verify all six joins on the two internal roles. It emits one safe receipt. Then run `python fit_finqa_e424.py` with the common options and `--device cuda --output SELECTION`. Use `--device cpu` for local diagnostics when intended. The fit prints the SHA-256 of `SELECTION/selection.safe.json` after all 20 selected state files have been written. The selection receipt records both role artifacts, the full tuning grid, exact selected rate/age, aggregate label-null overlap by candidate type, and paired exposure commitments.

## Blind rank

In a separate invocation, pass the trusted selection receipt SHA-256 emitted at fit close.

```text
python rank_finqa_e424.py --stage-sha256 STAGE
  --selection-dir SELECTION --selection-sha256 SELECTION_SHA
  --dev-bundle BLIND_DEV --dev-token-receipt-sha256 DEV_TOKEN
  --dev-encoding-sha256 DEV_ENCODING --device cuda --output RANK
```

The ranker checks all 20 model checkpoints, the whole tuning grid and its replayed selections before opening the development bundle. The output ranks every candidate and prints the SHA-256 of `RANK/rank.safe.json`. The owner grades independently after this seal. The owner grade takes the blind carrier and untouched gold under its own authority.

`ranking.private.npz` has exactly `scores` as FP32 and `ranked_ordinals` as int32 in shape 21 by 26,834. `candidate_indptr` is int64 with length 884. Elements of `scores` are in original candidate order. Each query slice of `ranked_ordinals` gives score-descending local ordinals with first native occurrence winning an exact tie. Methods are ordered `frozen_cosine` seed 0, then `true`, `permuted`, `type_calibrated`, `query_blind` in method-major order with seeds 424013, 424031, 424043, 424057 and 424069.

`rank.safe.json` has `study`, `protocol_sha256`, `stage_sha256`, `selection_sha256`, `token_receipt_sha256`, `encoding_receipt_sha256`, `tokens_sha256`, `features_sha256`, `blind_input_sha256`, `source_safe_sha256`, `rows`, `candidates`, `arms`, `ranking_sha256`, and `native_gold_opened`. Each ordered arm record contains only `arm` and `seed`. Verify the private rank package against this receipt before any owner key join.
