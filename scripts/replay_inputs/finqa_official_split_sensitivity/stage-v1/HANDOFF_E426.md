# E426 supervised lexical–dense blend

Source-only stage with three separate entry points. NumPy and Python 3.11 suffice. Selection, blind rank and grading are different invocations with independent output paths and asserted artifact hashes. The exact numerical and inference design is in `E426_METHODS.md`. Original E424 aggregate outcomes are outside all three inputs.

## Numeric roles

Provide four frozen E419 files per role in an exact mode 0700 bundle. Use original receipt filenames `token-receipt.safe.json` and `encoding.safe.json`. Include original mode 0600 `tokens.private.npz` and `features.private.npz`. Only fit and tuning also take the registered `owner-labels.safe.json` and mode 0600 `role-labels.private.jsonl`. Fit and tuning pin 3,021/449 questions and 93,454/13,197 candidate occurrences. Blind official development pins 883/26,834. Receipt mode may be 0600 or 0644.

Each role has an independent lexical directory containing `lexical.safe.json` and mode 0600 `lexical-rank.private.npz`. The NPZ has exact E424 schema. `scores` is FP64 shape `[1,candidates]`, `candidate_indptr` is int64 with `questions + 1` entries, and `ranked_ordinals` is int32 shape `[1,candidates]`, in stable native tie order. The receipt has exact keys `study`, `source_safe_sha256`, `blind_wire_sha256`, `rank_sha256`, `candidate_instances`, `questions`, `gold_opened`, and `implementation_sha256`. Optional `ranking_wall_s` is compatible with existing E424. Require `role` spelling `fit` or `tuning` for the train-internal lexical rings and the same implementation commitment in both. For dev, reuse exact E424 lexical receipt. The audited lexical studies are `e424-finqa-bm25-blind-v1` and `e426-finqa-bm25-blind-v1`. Every lexical receipt binds the corresponding E419 blind input.

The blend computes FP64 `20 * dot(q,k)` from the archived normalized E5 vectors, preserving E419 refs and complete list lengths. BM25 is min–max normalized within each list with exact zero for a flat list. The table indicator is from the archived numeric input. In each 3-variable convex fit, the four possible active bounds for the two nonnegative weights are solved by damped Newton with at most 100 steps per face. A projected-gradient infinity norm at most 2e-8 is required. Rate of nonconvergence is a diagnostic failure. Solver checks use NumPy FP64, 32 powers-of-half line-search trials and deterministic selection ordering. This is an implementation rule fixed before opening native scores.

## Fit and blind rank

Use generated canary `PYTHONDONTWRITEBYTECODE=1 python fixture_e426.py`. Then run the same verified source manifest with the exact native input pins.

```text
python blend_e426.py fit --stage-sha256 STAGE --output FRESH_FIT
  --fit-bundle FIT --fit-token-receipt-sha256 FIT_TOKEN --fit-encoding-sha256 FIT_ENC
  --fit-label-receipt-sha256 FIT_LABEL --fit-lexical-dir FIT_LEX --fit-lexical-sha256 FIT_LEX_PIN
  --tuning-bundle TUNE --tuning-token-receipt-sha256 TUNE_TOKEN --tuning-encoding-sha256 TUNE_ENC
  --tuning-label-receipt-sha256 TUNE_LABEL --tuning-lexical-dir TUNE_LEX --tuning-lexical-sha256 TUNE_LEX_PIN

python blend_e426.py rank --stage-sha256 STAGE --output FRESH_RANK
  --selection FRESH_FIT/selection.safe.json --selection-sha256 FIT_SELECTION
  --dev-bundle BLIND_DEV --dev-token-receipt-sha256 DEV_TOKEN
  --dev-encoding-sha256 DEV_ENC --dev-lexical-dir DEV_LEX --dev-lexical-sha256 DEV_LEX_PIN
```

Each command prints its completed receipt SHA-256. Fit produces `selection.safe.json` with both role hashes, all four tuning outcomes, projected-gradient certificates and the sole selected three coefficients. It accepts fit and tuning roles exclusively. Blind rank authenticates the fit seal first. Its rank receipt is `rank.safe.json` with `study`, `protocol_sha256`, `stage_sha256`, `selection_sha256`, `dev`, `rows`, `candidates`, `ranking_sha256`, `native_gold_opened`. Its `ranking.private.npz` uses the one-arm FP64 E424 ordering schema. The blind process consumes no E424 rank or state and no owner targets. All current outputs are born with mode 0600.

Allow up to 1 GB working memory. Select CPU resources only. Three E5 dot passes with ~51 million scalar feature products plus a 3-variable solve are expected to take minutes at most. Use a generated or accepted timing preflight before reserving larger resources. Real timing depends on host and artifact filesystem.

## Owner-only audit

After sealing both rank runs, run `audit_e426.py` with the exact same six dev flags as the `rank` invocation and these flags.

```text
--stage-sha256 STAGE
--selection FRESH_FIT/selection.safe.json --selection-sha256 FIT_SELECTION
--blend-rank-dir FRESH_RANK --blend-rank-sha256 BLEND_RANK
--e424-rank-dir E424_RANK --e424-rank-sha256 E424_RANK_PIN
--e424-selection-dir E424_SELECTION --e424-selection-sha256 E424_SELECTION_PIN
--projection EXACT_ORIGINAL_OWNER_DEV_PROJECTION --output ABSENT_AGGREGATE_JSON
```

The owner grader checks the archived E424 rank and selection source pins, training role equivalence, same blind E419 and lexical arrays, rank axes, bitwise query-blind twin equality, and five true state arrays. It replays true scores with portable FP64 arithmetic. An observed score replay error above 1e-3 closes the stage. The stress envelope follows the prospective formula and retains measured smaller replay differences. Only after score authentication does the grader open support ordinals and opaque grouping, which were locked by the original source. Program and numerical answer files are outside the interface. The output contains only grouped aggregate results, retains all 883 questions and 123 locked pairs across 99 components, and uses bootstrap seed 426211 and reproducible tie salts 426301–426332.

E426 reuses FinQA official dev. The extra comparison and address swapping are secondary results on that same source, with a fresh fit locked to the original train-internal roles.
