# E252 exact OpenBookQA scoring handoff

The untouched development run has **358** official dev questions in **297** components disjoint from the complete 500-question test after exact fact and question grouping. Development uses **46 B8 batches** with 341 questions at width 64 and 17 at width 128. The last batch in each bucket adds 3 and 7 duplicate pad rows, which are explicitly dropped. All source answers and facts stay outside the GPU stage. The held prompt and score reader remain blocked until the isolated competence result passes. The CPU fixture verified input shape, padding, original order, independent candidate-label tokens, causal checks on generated inputs, calibration stop behavior and seven-model truth gating. It did not measure RTX performance.

This directory is the source-and-code archive with the exact original E233 checkpoint and runtime code. The separate dev-reader archive contains only tokenized source inputs and a role-safe receipt. Verify both archive fingerprints supplied in the parent handoff. The role-safe and source-safe JSON files contain only counts and integrity commitments. Keep each local `standard-truth-private.json` separate from GPU runs, wire archives and scheduler paths. The source study has no external facts, no gold fact prompt, no generated trigger answer and no Qwen.

## Development

Use a fresh cluster directory for the source bundle, a different fresh directory for the dev reader archive, and an existing private output parent. The GPU task requests one Joel RTX PRO 6000 for at most 12 minutes. Set `STAGE_SHA` to the attested SHA-256 of `E252_READER_STAGE.sha256`, supplied separately. The model root is the previously authorized, read-only checkpoint archive used by E233.

```sh
stage=/approved/cluster/E252/stage
dev=/approved/cluster/E252/dev-reader
work=/approved/cluster/E252/dev-results
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
lock=4809612d462873e009c904025109c5220b427e4d119080c427c3b5a70033b5b7
pin=ffb28cd4fcec25fd8c5a78cec77a5b060361c9cad9527cba90ca01f0a325bcf6
stage_sha="${STAGE_SHA:?use the independently supplied stage manifest digest}"
sbatch --parsable "$stage/e252_read.sbatch" "$stage" development "$model" "$work" \
  "$dev/wire-private.json" "$dev/role-safe.json" "$pin" "$stage_sha" "$lock"
```

The job writes a source-authenticated terminal, generated resource admission and private label-distribution record in `run-JOBID-0`. Grade only in the original local CPU custody or in a separately approved isolated grading role. If raw private score output cannot transfer into the approved CPU custody, keep it in place and stop before joining labels. Give the authorized CPU grader the full sealed three-file terminal directory, exact terminal digest printed by the GPU job, the original source-safe files and label-free dev wire. Do not attach any answer key for GPU inference.

```sh
python3 -B grade_e252.py --role development --lock-sha256 "$lock" \
  --role-receipt "$dev/role-safe.json" --role-sha256 "$pin" --wire "$dev/wire-private.json" \
  --truth "$LOCAL_SOURCE/development/standard-truth-private.json" \
  --terminal "$DEV_RETURN/terminal.json" "$DEV_TERMINAL_SHA" --out "$LOCAL_TRIAL/dev-decision.json"
```

The only passing condition is the untouched checkpoint at **≥40% accuracy** and four-choice NLL **strictly below log 4**. A miss is recorded as a plain-letter competence stop. No rerender, recalibration or scoring substitution occurs in this experiment.

## Held reader and exact full-test score

Only the sealed passing CPU dev-decision may activate the following private local held-wire preparation. Its exact digest is separately registered. Supply the original pinned tokenizer and its config alongside it. Do not send these two truth files to the reader.

```sh
python3 -B roles.py --role held --lock-sha256 "$lock" \
  --blind-input "$LOCAL_SOURCE/held/standard-input-private.json" --tokenizer "$TOKENIZER" \
  --dev-decision "$LOCAL_TRIAL/dev-decision.json" --dev-sha256 "$DEV_DECISION_SHA" \
  --out "$LOCAL_TRIAL/held-wire"
```

Stage only the held `wire-private.json`, `role-safe.json` and positive `dev-decision.json` aggregate with matching pins. Only an authorized parent schedules the array. Pick a concurrency limit that complies with the existing allocations. These requests name Joel and use no Bala reservation.

```sh
sbatch --parsable --array=0-6%2 "$stage/e252_read.sbatch" "$stage" held "$model" \
  "$HELD_OUTPUT_PARENT" "$HELD_STAGE/wire-private.json" "$HELD_STAGE/role-safe.json" \
  "$HELD_ROLE_SHA" "$stage_sha" "$lock" "$HELD_STAGE/dev-decision.json" "$DEV_DECISION_SHA"
```

For the sealed CPU held grade, add exactly seven `--terminal PATH SHA` arguments in index order, then bind the same dev decision and role seal. The released source digest is `20d84c6f…` and the exact held view order is bound by the post-gate role receipt. The scorer checks that every checkpoint has exactly the same protected wire fingerprint and original order, same A–D display role per row, 500 finite four-way distributions, correct isolated admission and actual B8 counts. Only then does it open the held truth digest pinned in `source-safe.json`. It checks all 500 distinct publisher IDs, identity order, 415 aligned connected source components, independent canonical all-A 138/500, and the official formula for single-answer tasks. Each `--terminal` points to its own directory containing its associated `admission.json` and `private-four-choice-scores.json`.

- Index 0 is untouched pretrained.
- Indices 1 and 2 are seed 731201 KAM and dot.
- Indices 3 and 4 are seed 731211 dot and KAM.
- Indices 5 and 6 are seed 731221 KAM and dot.

```sh
python3 -B grade_e252.py --role held --lock-sha256 "$lock" \
  --role-receipt "$LOCAL_TRIAL/held-wire/role-safe.json" --role-sha256 "$HELD_ROLE_SHA" \
  --wire "$LOCAL_TRIAL/held-wire/wire-private.json" --truth "$LOCAL_SOURCE/held/standard-truth-private.json" \
  --dev-decision "$LOCAL_TRIAL/dev-decision.json" --dev-sha256 "$DEV_DECISION_SHA" \
  --terminal "$R0/terminal.json" "$P0" --terminal "$R1/terminal.json" "$P1" \
  --terminal "$R2/terminal.json" "$P2" --terminal "$R3/terminal.json" "$P3" \
  --terminal "$R4/terminal.json" "$P4" --terminal "$R5/terminal.json" "$P5" \
  --terminal "$R6/terminal.json" "$P6" --out "$LOCAL_TRIAL/held-e252-safe-aggregate.json"
```

The portable result contains accuracy, conditional four-way label NLL, tie and denominator counts, paired connected-component intervals and width-resolved latency and CUDA peaks. It contains no source prompts, individual facts, per-question scores, labels or original IDs.
