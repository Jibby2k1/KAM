# E436 owner-local operand grader

The exact scope is the 230 E434 selected same-inventory triplets, 148 conservative report components and 690 views. Do not give a decoder or ranker any owner target. Run the grade only after the inference receipt and predictions are separately sealed.

```text
OPENBLAS_NUM_THREADS=1 python3.11 -B grade_e436.py
  --grade-stage-sha256 OWNER_GRADE_STAGE
  --inference-stage-sha256 b77f6a14108fe3887267f2e93c84bec295d97b1fb39085673e3f473b08bf56d0
  --qualification-safe E434_CAPACITY/qualification.safe.json
  --packet-safe E436_PACKET/qualification.safe.json
  --inference-wire E436_PACKET/inference-private/reader.jsonl
  --prediction-safe INFERENCE_OUTPUT/predictions.safe.json
  --prediction-safe-sha256 EXACT_PREDICTION_RECEIPT_SHA256
  --predictions INFERENCE_OUTPUT/predictions.private.jsonl
  --owner-key E436_PACKET/owner-private/grounding-and-role-key.jsonl
  --author-code ORIGINAL_PINNED_FINQA_EVALUATE_PY
  --reader-job-id READER_SLURM_ID
  --output FRESH_ABSOLUTE_OWNER_SAFE_JSON
```

If E429's original exposure artifacts are available, add both `--e429-source-safe E429_OWNER/source.safe.json` and `--e429-exposure E429_OWNER/owner-private/source-exposure-membership.private.json` to verify and score the 21-case predefined report-separated sensitivity. The source and membership digests are compiled into the grader. It also verifies the one-to-one join between the frozen opaque E434 report groups and the original E429 conservative components. The cohort's 21 records cannot authorize independent transfer. Job ID flags are optional, and an owner-local grade may omit `--grade-job-id`. The command prints the safe grade SHA-256.

All private wire files must be regular owner files with mode 0600. Both original and released E434 safe receipts are pinned, and the release's full count geometry must match the original. The grader requires original B16 widths, 96-token cap, EOS IDs and RTX/PyTorch/BF16/SDPA setup. It verifies sorted exact view IDs, actual full inference and prediction hashes, and observed batch, stop and token totals. The E434 input and owner keys use their original canonical ASCII JSONL. Predictions retain the reader's canonical UTF-8 JSONL and exact completion whitespace. Only after all blind checks pass does the grader open the role and program reference key.

The grader accepts the original E425 JSON grammar and executes its registered one-step add, subtract, multiply and divide subset with the pinned author evaluator. No full-table archive is read. Original, operand and same-row sham references independently replay in the author evaluator and exact fraction arithmetic. For the main metric each operand completion runs once. Compare its same author result with both the changed and stale targets. Invalid, abstaining, out-of-scope and nonexecutable outputs remain failures in the full denominator. An exact fraction replay is a separate audit of author rounding. A reference-grounded correct result also uses the exact expected operation and both exact numeric operands, modulo commutativity only for add or multiply. This measure anchors the selected operand to the E434 edit and the second value to the role-specific author reference.

Keep all 230 registered triplets in the primary outcome. A positive decision requires at least +5 percentage points changed-minus-stale, a paired whole-report two-sided 95% lower endpoint above zero, and a paired one-sided sham-minus-original 95% lower endpoint above −5 points. One shared 20,000-draw PCG64 report resample uses seed 436013. Subset summaries use the same draws and preserve their own denominators. One-sided sham stability, author-correct triplets, exact grounded correct switches/triplets, overall lane execution, syntax and source-type scopes are reported separately. Conditioning on a correct original answer is secondary. No IDs, completions, original texts or per-case targets are output.

## Generated qualification

Run `python3.11 -B fixture_e436.py --author-code ORIGINAL_PINNED_FINQA_EVALUATE_PY` with NumPy, SymPy and tqdm installed. The fixture runs the real pinned evaluator on generated arithmetic, independently checks finite report resampling and gate boundaries, reproduces the original prediction UTF-8 encoding and invalid program branches, tests source edit/role and grouped-subset invariants, and proves the owner key is not opened after a mutated blind result.
