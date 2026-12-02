# ContractNLI E430 owner grading

See the [exact grading prospect](PROSPECTIVE_GRADE_E430.md) for scope, custody and statistical rules. This package contains the source and a reproducible generated test only. The native grader runs wherever the project already has authorized custody of the exact artifacts.

## Generated fixture

```bash
shasum -a 256 -c E430_GRADE_SOURCE.sha256
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_grade_e430.py
```

Python 3.11 and NumPy 2.4.6 reproduced the generated receipt. The fixture builds 19 fictional frozen ranks for three twin documents, enumerates all 81 ternary raw-score assignments for one four-comparison direction, independently calculates fractional AP, checks both seed-and-document intervals and tests an exact owner join. It rejects bad stable ties, signed-zero differences in a candidate-only score, mismatched candidate-reference order, duplicated family components and inconsistent keys.

## Owner-local invocation

Run separately for `--role dev` and `--role test`. The grade denominator is 24 dev documents and 4,574 candidate occurrences, or 64 test documents and 11,030 candidate occurrences. Each document has two endpoints. Rank, selection and stage hashes come from independently authenticated E430 rank custody. The token receipt must match the rank's own artifact commitment. The owner-offset file comes from the same original token projection, even when the encoder bundle kept the receipt and token archive separately.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B grade_e430.py \
  --role test \
  --source-aggregate /absolute/selected/aggregate.safe.json \
  --source-verifier /absolute/selected/verification.safe.json \
  --rank-receipt /absolute/rank/rank.safe.json \
  --rank-sha256 "$E430_RANK_PIN" \
  --rank-data /absolute/rank/ranking.private.npz \
  --selection /absolute/fit/selection.safe.json \
  --selection-sha256 "$E430_SELECTION_PIN" \
  --stage-sha256 "$E430_MATCHED_RANKER_STAGE_PIN" \
  --token-receipt /absolute/blind/token-receipt.safe.json \
  --tokens /absolute/blind/tokens.private.npz \
  --owner-offsets /absolute/blind/offsets.owner-private.json \
  --owner-key /absolute/selected/owner-key.private.json \
  --output /absolute/owner/e430-test-grade.safe.json
```

Use absolute nonsymlink paths and a fresh output filename. Source, rank and carrier seals are checked before author gold is read. Private files must be mode 0600. Neither the original reader prose nor model states are inputs. The code emits either the aggregate SHA-256 or a fixed stop code. The output contains no per-row scores, identifiers, labels, source text, or addresses.

The source capacities distinguish a separate top-k list for each hypothesis versus a common list for the twin. Binary totals use exact count arithmetic. AP and the common resampled percentile intervals use float64. Whole-pool score ties use the stable ordinal order for ordinary retrieval and any exclusive raw-score tie breaks strict twin recovery.
