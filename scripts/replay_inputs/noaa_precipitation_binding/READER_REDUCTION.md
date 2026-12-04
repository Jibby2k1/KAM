# Owner reduction for the frozen NOAA development reader

The reducer authenticates the sealed worker score bytes, the registered token
wire, and the owner release before grading. The authenticated release binds
the owner grading key and both worker source files. The reducer checks every
view against its unique typed source observation. The source identity key is
outside this grader. The raw tape follows the native reader's B-minus-A
convention. Wire index zero places recorded zero at A and at least 1 mm
at B. Wire index one reverses their positions. An exact tie fails that
presentation.

Each of the 28 contexts contributes four separate queries presented in both
option orders. A query is strictly correct if both orders pass. A context
is strictly correct if all four queries pass in both orders. Report each
of the two controls for the 14 diagnostic and the 14 natural filler
contexts independently. The diagnostic gate requires 12 target-only strict
contexts, 10 full-packet strict contexts, and at least 101 correct full
presentations of 112.

The aggregate receipt reports pooled, per-order and both-order accuracy,
strict context counts and the paired difference between full and target-only.
Pointwise 95% percentile intervals resample whole contexts, with shared
draws across paired controls. They describe this development panel for
one fixed reader. Invalid digests, malformed margins and other admission
failures stop before an output is written. A scientific competence miss
produces a safe receipt with the failed criteria.

```sh
python3 -B fixture_development_reader_reduction.py
python3 -B reduce_development_reader.py \
  --raw-scores "$RAW_SCORES" --raw-sha256 "$SEALED_RAW_SHA256" \
  --wire "$TOKEN_WIRE" --wire-sha256 "$SEALED_WIRE_SHA256" \
  --release-dir "$OWNER_RELEASE_DIR" --release-sha256 "$SEALED_RELEASE_SHA256" \
  --grade-key-sha256 "$SEALED_GRADE_SHA256" --output "$NEW_OWNER_SAFE_RECEIPT"
```

The optional independent grade digest must match the grade digest already
sealed in the owner release. The receipt contains no view IDs, observation
IDs, token rows, source rows or individual margins.
[Registered reader competence gate](READER_DEVELOPMENT.md)
