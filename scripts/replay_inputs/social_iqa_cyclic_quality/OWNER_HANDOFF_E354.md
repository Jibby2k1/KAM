# E354 owner-only replay handoff

The original E354 prospective and threshold hashes remain unchanged. This subsequent owner stage adds immutable dependencies, a durable prediction-only seal, and a scorer. It checks the original completed E350 result by exact alphabetic replay on all seven slots and both model means. It makes no external request and has no model execution path. The generated fixtures use the actual pinned E350 arithmetic and author-key decoder with a synthetic archive and no author rows.

## Verify locally

```sh
shasum -a 256 -c E354_OWNER_STAGE.sha256
python3.11 -B fixture_owner_e354.py --e350-root /absolute/path/to/E350/source-code
```

Use Python 3.11 with NumPy from the exact E350 owner-scoring environment. The E350 source-code directory must contain the authenticated parent manifests. Supply the same inherited directories and proof used for original E350. Use existing owner-only parent directories and fresh output paths.

## Prediction-only seal

This command accepts a safe source receipt and does not accept an archive path. It recomputes all seven authenticated readers and hashes the two triples and baseline's canonical winners and complete tie sets in both float64 and rational arithmetic. The safe output also records the residual proof digest, exact numeric disagreement counts, grouped source/reader commitments and only aggregate nonprivate observations. The receipt is written, synchronized and authenticated again before its SHA-256 is printed.

```sh
python3.11 -B owner_e354.py predict \
  --e350-root "$siqa_code" --piqa "$siqa_piqa" --piqa-audit "$siqa_piqa_audit" \
  --e314 "$siqa_e314" --e334 "$siqa_e334" --results "$siqa_results" --inference "$siqa_inference" \
  --qualification "$siqa_qualification" --qualification-sha256 "$siqa_qualification_sha" \
  --source-safe "$siqa_source/source.safe.json" --output "$siqa_prediction_receipt" \
  --authorization owner-Social-IQa-E354-blind-prediction-seal-only
```

## Validation-key release and aggregate

Use the stdout hash from the previous independent phase and the exact already authenticated completed E350 owner aggregate hash. Choose a distinct fresh output. This CLI authenticates both receipts against the same seven raw terminal digests and group/source projection before it obtains the author key. It uses the E350 decoder to open that exact author validation member and checks the exact digest from the parent grade. The original complete letter report is compared byte for byte before scoring any comparison. A numeric tie mismatch between E354 float64 and exact arithmetic keeps the E354 statistics diagnostic and prohibits quality promotion.

```sh
python3.11 -B owner_e354.py grade \
  --e350-root "$siqa_code" --piqa "$siqa_piqa" --piqa-audit "$siqa_piqa_audit" \
  --e314 "$siqa_e314" --e334 "$siqa_e334" --results "$siqa_results" --inference "$siqa_inference" \
  --qualification "$siqa_qualification" --qualification-sha256 "$siqa_qualification_sha" \
  --source-safe "$siqa_source/source.safe.json" --source "$siqa_source" \
  --prediction "$siqa_prediction_receipt" --prediction-sha256 "$siqa_prediction_sha" \
  --e350-completed "$siqa_complete" --e350-completed-sha256 "$siqa_complete_sha" \
  --output "$siqa_comparison_receipt" --authorization owner-Social-IQa-E354-validation-key-after-both-seals
```

Share only the E354 prediction receipt and comparison aggregate. No model score vectors, per-row mask values or labels are written. No raw data, timing or architecture fit is part of these two commands.
