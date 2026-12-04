# Western development reader competence

The released worker evidence contains 28 western station-pair/date-pair development contexts and four separate questions per context. The reader sees the same four authentic observations in two packets for all four `full` queries. For `target_only`, it sees exactly the single observation matching the requested station and date. The packet split follows frozen scope slots and is independent of precipitation. Both presentations use the same opaque aliases and both answer orders. The worker sees measured values and scope rows. The owner retains the checkerboard and filler memberships, source identities, and grading key. [Development source design](DEVELOPMENT_PROSPECTIVE.md) · [Worker renderer](reader_tokens.py)

Comparing the two presentations can establish whether the frozen reader maps verified measurements to the two output categories under both option orders. A competent target-only reader with weaker full-packet results gives a within-context test of the added scope-selection burden. That comparison also changes context length and the number of irrelevant observations. Report paired differences and both-order correctness by whole four-question context. Use the result as a competence check before a learned-head comparison. The two presentations leave the exact target measurement visible and therefore do not test necessity, restoration, or scope-aware rejection of a same-category sham.

## Natural causal extension

Before any four-world test, freeze a new source-only acquisition and donor-selection protocol. Source donors from an extra station/date scope in the same two-station family, using the same publisher cross-check, unit, endpoint and quality policies. Keep each donor outside every scope of the 28 released target and filler contexts and maintain the prior source and date reservations. To preserve one queried cue without substituting another focal cell, a straightforward sham uses the same station on a fresh admissible date. Prequalify both measured categories on the donor candidate list, then match in the owner-side intervention builder. Keep the cohort membership and orientation sealed from the worker and from model-visible metadata. Check all copies, matching token coordinates and unchanged nonintervened text under the actual template before any model evaluation. Stop the four-world extension if the frozen donor coverage or source checks fail. [Generated four-world fixture](context_fixture.md)

## Worker token tape

The renderer validates the exact worker evidence and requests sealed under commit `36e11c87`. It checks owner-only source file permissions, one exact native observation per scope, and complete linkage of all 112 opaque requests. It roundtrips every presented amount in decimal tenths through the prompt and validates every complete chat token tape and both answer continuations. In the sealed local render, `target_only` occupied 87 tokens and `full` 152 across both mirrors and all views. A/B continue the empty assistant turn as token IDs 32/33. The first token is BOS 128000. [Aggregate token rendering receipt](reader_token_render.safe.json)

The output file `worker-token-tape.private.json` is owner-only. Its top-level study is `kam-noaa-western-reader-wire-v1`. Each row has an opaque request ID and two token arrays per presentation, in ordinary then reversed answer order. Both the owner-only output folder and the pinned source files are required for replay. The aggregate receipt contains input and output commitments and counts. Release of source rows, tokenized prompts and role keys is outside this handoff.

```sh
python3.11 -B reader_tokens.py \
  --evidence "$WORKER_EVIDENCE" --requests "$WORKER_REQUESTS" \
  --tokenizer "$LLAMA_TOKENIZER_JSON" --tokenizer-config "$LLAMA_TOKENIZER_CONFIG" \
  --output-dir "$FRESH_OWNER_OUTPUT"
```
