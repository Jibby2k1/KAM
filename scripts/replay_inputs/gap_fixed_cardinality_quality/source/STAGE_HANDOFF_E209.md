# E209 · Independent-title GAP calibration and held release

Source qualification passed for 96 calibration and 384 held cases. It independently replayed all original offsets, title disjointness and label-independent assignments. The one-pass assignment is exactly balanced in both roles. The selected native labels remain in independent protected source directories. This handoff uses the original E191 prompt, tokenizer, full decoder mode and seven checkpoint identities.

The calibration reader transport contains 192 token presentations and the role source receipt, with widths 48 at 128, 136 at 192 and 8 at 256. It supplies no scorer labels or protected author metadata. The source-only archive contains the code and safe frozen commitments. The held token wire and transport require affirmative calibration, and no held reader bundle has been created. Both jobs use the same source archive in fresh role-specific directories. Preserve the original checkpoints and custodian roles. No HPG submission is made by this handoff.

## Calibration

Create an independent output parent and extract the code and calibration transport into separate directories. Supply the existing registered E191 model root. The batch wrapper accepts stage, role, model root, output parent, token wire, role receipt and its exact SHA-256. The calibration role accepts no release arguments.

```bash
sbatch "$stage/e209_score.sbatch" "$stage" calibration "$model" "$cal_output" \
  "$cal_input/reader-private/wire.json" "$cal_input/role-source-receipt.json" "$CAL_SOURCE_SHA"
```

At the authorized scorer, obtain the complete score seal and terminal digests independently. Derive offsets using the calibration seal and the metadata-only receipt. The fit subcommand has no source label or scorer arguments. Only after its standalone offsets seal, run the calibration competence step using the separately kept qualified blind source and qualified labels. This step cannot select or refit offsets. It requires untouched pooled accuracy at least 0.60 and positive margin over nearest marked mention. A miss writes the frozen aggregate stop and exits 2.

```bash
python3.11 -B analyze_e209.py fit --role calibration --run "$CAL_RUN" \
  --source "$CAL_RECEIPT" --source-pin "$CAL_SOURCE_SHA" --seal "$CAL_SCORE_SHA" \
  --terminal-pin "$CAL_TERM_SHA" --output "$OFFSETS"

python3.11 -B analyze_e209.py grade --role calibration --run "$CAL_RUN" \
  --source "$CAL_RECEIPT" --source-pin "$CAL_SOURCE_SHA" --seal "$CAL_SCORE_SHA" \
  --terminal-pin "$CAL_TERM_SHA" --offset-file "$OFFSETS" --offset-pin "$OFFSET_SHA" \
  --blind-source "$QUALIFIED/calibration/reader-private/source.json" \
  --gold "$QUALIFIED/calibration/scorer-private/labels.json" --output "$CAL_DECISION"
```

## Held release

Independently verify the exact positive calibration decision and offsets SHA-256 values. On the authorized local source host, materialize only the already-qualified held role. The held preparer checks those two files before opening any held reader-source bytes. It writes no scorer stream.

```bash
python3.11 -B materialize_e209.py --role held --source-root "$QUALIFIED" \
  --tokenizer "$PINNED_E191_TOKENIZER" --output "$HELD_INPUT" \
  --offset-file "$OFFSETS" --offset-pin "$OFFSET_SHA" \
  --dev-decision "$CAL_DECISION" --dev-pin "$CAL_DECISION_SHA"

python3.11 -B transport_e209.py --role held --materialized "$HELD_INPUT" \
  --source-pin "$HELD_SOURCE_SHA" --offset-file "$OFFSETS" --offset-pin "$OFFSET_SHA" \
  --dev-decision "$CAL_DECISION" --dev-pin "$CAL_DECISION_SHA" --output "$HELD_READER_ARCHIVE"
```

The held scorer wrapper uses the calibration argument signature with the role set to held and four trailing arguments in this order. Offsets path, offsets digest, positive calibration decision path, decision digest. Use a separate output parent and run after the calibration job and grade have completed. The held aggregate subcommand uses the held sealed run and source receipt, held blind source and held protected gold, then the same four release options. It computes the assigned one-pass prediction from the single corresponding margin and the pooled reference from both scores already in custody. It also reports the label-dependent any-order selector ceiling separately.

No program reads study outcome information while staging. Generated checks cover the original paired format, arithmetic, shared scalar offsets, ties, authentic seven-score fit, tamper failure, and held denial on missing or negative competence. Both jobs still require the generated CUDA canaries and resource admission before native token-wire access.
