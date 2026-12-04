# Invented-language rule-by-scenario reader check

This small canary asks the untouched reader to follow an explicit hypothetical rule while both its direction and the scenario vary. The 24 invented families come with two fixed candidate names and an unrelated sentence that provides a matched nuisance condition. The publisher's official QuaRTz scores and the test role stay separate. [Frozen conditions and outcome definitions](PROSPECT.md) · [Invented inventory](invented_families.json)

Render with the exact Llama tokenizer and chat template. `PYTHONPATH` should contain the directory with the existing [tokenizer admission code](../noaa_precipitation_binding/reader_tokens.py). Pass the committed family file and its SHA-256, the prospect, tokenizer and tokenizer configuration to `render_canary.py`. Its fresh output keeps `worker/wire.private.json` and `owner/grade-key.private.json` separate. The owner can retain `render.safe.json` as the wire and key digest receipt. The two generated fixtures test both sides of the scoring interface.

```sh
python3.11 -B render_canary.py --families invented_families.json \
  --families-sha256 473d59a6e793bdb53914d59c5fdb9c882f85dc54697f70f0b5ff052f5c250b4c \
  --protocol PROSPECT.md --tokenizer "$TOKENIZER_JSON" \
  --tokenizer-config "$TOKENIZER_CONFIG_JSON" --out "$FRESH_RENDER"
python3.11 -B fixture_run_canary.py
python3.11 -B fixture_grade_canary.py
```

Stage only the worker wire, `PROSPECT.md`, `run_canary.py` and `canary.sbatch` in the private HPG worker stage. Name the wire `wire.private.json` and bind all four files in `SOURCE.sha256`. Submit `canary.sbatch` with the stage path and wire digest. The worker writes `canary-raw-scores.private.json` with the native answer differences; it has no grade key. After the completed GPU run, seal the raw digest and put the grade key in a separate owner directory. Stage `grade_canary.py` and `grade_canary.sbatch` under `GRADER.sha256`. Submit the owner CPU wrapper with the stage path, owner key path, wire digest, raw digest and grade key digest. The aggregate `canary.safe.json` reports all four arms and the frozen competence gate.
