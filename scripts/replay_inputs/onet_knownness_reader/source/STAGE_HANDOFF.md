# E220 isolated local HPG stage

One executable stage per role and per checkpoint. The archive contains no native rows, title strings, scorer roles or predictions. It reuses the E197 model and six adapter checksum roster. The separately named calibration token input stays private, and the model never receives a role label or owner code as text. [Protocol](PROTOCOL_E220.md)

Local calibration materialization uses the exact historical tokenizer and E219 owner-only source roster. Both the scorer and the held reader stay unopened during this step. The validated first role has 96 banks, 350 deduplicated candidate pieces, 480 queries and 960 B8 calls, all at width 96. The two one-token answers are IDs 362 and 426. No model inference is used for materialization.

```sh
python3.11 -B source_e220.py --role calibration --e219 "$E219" --tokenizer "$TOKENIZER" --output "$CALIBRATION"
```

For a held run, `source_e220.py` also requires `--decision "$CAL_DECISION" --decision-sha "$CAL_DECISION_SHA"`. The generated readiness run checks the causal mask on B8, deploys no raw deduplication and projects a fully loaded single-arm job before role-wire access. The resource envelope is one Joel RTX PRO 6000, 4 CPUs, 40 GiB host and 25 minutes. `--arm 0…6` follows `plan.json` checkpoint order, and the launcher optionally supports specified Slurm array indices using the `array` selector. The submitter controls concurrency. The HPG model root is the same protected E191 root authenticated for E197.

```sh
sbatch "$stage/e220_reader.sbatch" "$stage" calibration "$arm" "$model" "$cal_work" \
  "$cal_source_receipt" "$cal_reader_wire" "$cal_source_sha" "$fixture_sha" "$stage_sha"
```

For held submission append separate release path and checksum and use held-only source receipt, reader wire and work parent. Every `terminal.json` seal is checkpoint-specific. For calibration grading, create a local run index mapping the seven string tags to `{"path": "/absolute/run/terminal.json", "sha256": "[digest]"}`. Its prediction receipts and private scorer wire remain separately controlled. The grader authenticates all seven seals and exact query IDs before opening the scorer file. For held grading append `--decision` and `--decision-sha` to bind the prior calibration decision. Use no fabricated threshold for native runs.

```sh
python3.11 -B grade_e220.py --role calibration --terminals "$CAL_INDEX" --source "$CAL_SOURCE" \
  --source-sha "$CAL_SOURCE_SHA" --wire "$CAL_WIRE" --gold "$CAL_GOLD" --output "$CAL_DECISION"
```

The CPU checks use actual generated tiny Llama with inherited KAM and dot modules, scalar masks, identical carriers, active positive repeat mutation and raw same-shape candidate reorder controls. Separate generated fake receipts exercise seven-arm gating, one finite versus six fallback thresholds, reader/scorer order, score tampering and major-paired uncertainty. No GPU trial has yet validated this stage. The submitter should check the generated admission receipts before collecting any role predictions.
