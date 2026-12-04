# Preserve the exact qualified value-ray tensors

This module provides an exact replay to the Natural Questions engineering study. A complete answer-closed geometry worker holds four FP32 covectors and 56 represented BF16 endpoints for each of its 16 articles. It also holds one FP64 4,096 × 64 orthonormal basis per fit. The independent CPU seal checks the precise saved bytes. A separate GPU score job can then use those particular words without refitting or issuing a second reverse pass. The artifact contains no answer scores, logits, text, tokens or new data.

## Geometry and independent seal

Use the original unchanged geometry and native contract. A fit with any failed article has no tensor artifact. Keep its original aggregate geometry stop. After all 16 rows pass, first write the private scalar geometry tape and obtain its exact SHA. Prepare the per-article inputs under that tape's exact ordered handles.

```python
from value_direction_exact_tape import write_tape, verify_file, load_tape

record = {"id": geometry_row["id"], "gradients": design[0], "endpoints": design[2]}
bank_rows = {
    case.row["id"]: {bank: len(metric.source_rows(case, bank)) for bank in ("W", "C")}
    for case in original_cases
}

geometry_arguments = {
    "seed": seed,
    "job_id": geometry_job_id,
    "geometry_tape_sha256": geometry_json_sha256,
    "fit_authority_sha256": fit_authority_sha256,
    "geometry_rows": checked_geometry_rows,
    "bank_rows": bank_rows,
    "word_commitment": ancestor.word_commitment,
}
receipt = write_tape(private_path, **geometry_arguments, basis=basis, records=records_in_geometry_order)
```

Keep `tensor_tape_sha256`, `tensor_tape_bytes` and `basis_words_sha256` under the corresponding authenticated geometry fit receipt. Each fit must bind `articles=16` and `tensors=961`, including its single basis. Publish the fit bundle only once after both artifacts are complete. The independent owner CPU seal calls `verify_file(private_path, expected_sha256=..., expected_bytes=...)` for each of the three complete fit receipts. This operation checks a mode-0600 regular file in a protected directory with no symlink or hard link. It streams the exact size and digest and never deserializes the file.

## Score admission

The scoring job reauthenticates the original geometry JSON and full cohort under the independent common seal. Resolve its original typed positions and exact bank row counts independently. Bind `geometry_arguments` to the original worker job and authority, with the signed receipt's exact tensor and basis commitments.

```python
basis, records_by_article = load_tape(
    private_path, **geometry_arguments,
    expected_sha256=receipt["tensor_tape_sha256"],
    expected_bytes=receipt["tensor_tape_bytes"],
    expected_basis_sha256=receipt["basis_words_sha256"],
)
```

Loading uses CPU `torch.load(..., weights_only=True)` only after streaming file verification. Each tensor is validated independently as finite with the fixed dtype, rank and row count. The owner verifies all covector and endpoint words against the original commitments. Validate the basis against the exact original represented up matrix with the caller's predeclared reconstruction check. The original native stock context, score and edit parity controls still apply. An independently evaluated FP32 shadow stock forward supplies any stock-only score the scoring function requires. The stored per-article gradients and endpoints supply the edited score and VJP calculation.

`audit_records` compares a candidate CPU tape to those same original geometry hashes without opening outputs. It only reports total covector, endpoint and article mismatch counts. It treats signed zero and other distinct represented words as distinct. Malformed records fail with a categorical message. Ordinary loading fails on any mismatch and releases no record.

## Generated fixture

```sh
python -BWerror fixture_value_direction_exact_tape.py --ancestor "$OLD_RECIPIENT_SOURCE/run_recipient_age.py"
```

The fixture executes just the original archived hash function from code and constructs 16 invented articles with native tensor widths and precisions. It tests exact roundtrip, mode and link checks, byte modification, original fit and basis binding, forbidden overwrite, changed basis geometry, malformed shapes and dtypes, nonfinite tensors, reordered article handles, failing geometry, and aggregate diagnosis of signed-zero changes. No actual tensor file, native model or publication result was accessed.

Launch in the original four-phase order from an independent stored-word stage. Authenticate the full original registered source before running any fixture or model worker.

    sbatch [three non-Bala GPUs] value_replay.sbatch geometry SOURCE_SHA
    sbatch [one CPU] value_replay.sbatch seal SOURCE_SHA SEED JOB EXEC_SHA GEOMETRY_SHA [...]
    sbatch [three non-Bala GPUs] value_replay.sbatch score SOURCE_SHA SEAL_JOB SEAL_SHA
    sbatch [one CPU] value_replay.sbatch grade SOURCE_SHA SEAL_JOB SEAL_SHA SEED JOB EXEC_SHA SCORE_SHA [...]

Keep all subordinate artifacts in owner custody. One successful score receipt binds the exact protected tensor digest used for its fit. The independent CPU grade verifies each association once more. [Frozen technical amendment](AMENDMENT.md)
