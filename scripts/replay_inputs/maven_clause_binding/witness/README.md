# MAVEN witness review replay

The [witness protocol](../WITNESS_PROTOCOL.md) defines a fixed model-assisted check on source grounding. The [design memo](DESIGN_PROSPECT.md) predates the source census. The [source admission](../MAVEN_SOURCE_ADMISSION.md) and [history projection](../HISTORY_PROJECTION.md) document the source and reservations used by the [witness sealer](WITNESS_SEAL.md).

## Generated checks

Run these from this directory with Python 3.11. The sealer fixture imports the checked source census and its fixture from the parent directory.

```sh
python -B -W error fixture_witness.py
PYTHONPATH=.. python -B -W error fixture_seal_maven_panel.py
bash -n review.sbatch && bash -n grade.sbatch
```

## Owner-side execution

1. Run the source sealer twice on the same authenticated material using the owner-only command in the [sealer notes](WITNESS_SEAL.md). Keep the resulting packet directories separate. Confirm their manifest, reviewer wire, and grading-sheet commitments match.
2. Each reviewer gets its own `wire.private.json`. It contains opaque request IDs, the unmodified full article, a byte extent for one marked event, the event type and role, and two options. The owner retains the answer mapping separately. Set `umask 077` and keep stage directories at mode 0700 and custody files at mode 0600.
3. Run `review_worker.py preflight` for each reviewer on CPU with `--wire`, `--wire-sha256`, `--protocol`, `--reviewer`, `--model-root` and a fresh `--output`. Check the preflight commitment independently before starting `review_worker.py run` with the same inputs plus `--preflight` and `--preflight-sha256`. The run uses a fresh output directory and the pinned local model. It emits a private prediction tape and an aggregate-safe reviewer receipt. The published source includes no model weights, packets, or predictions.
4. Run `grade_reviewers.py` in owner custody after both scopes finish. Supply `--packet-root`, `--manifest`, `--manifest-sha256`, `--protocol`, both reviewer directories and their independent safe receipt hashes, and a fresh `--output`. The grader authenticates both reviewer receipts and prediction tapes before opening the grading sheet. It reports aggregate counts for the full sample and both geometry strata.

`review.sbatch` and `grade.sbatch` are the exact wrappers from the registered HPG execution. They bind the original private source replays, account assignments, and reviewer/preflight receipts. `review-stage.SHA256SUMS` is the archived model-stage file manifest. To check the source tree in a staging directory, copy it there as `SHA256SUMS` alongside the named files and the parent `WITNESS_PROTOCOL.md`, then run `sha256sum --check SHA256SUMS`. The owner wrapper also verifies the original `program.tar` with SHA-256 `ce1e50ee63cb823942ac434b14b3c1e821878cf1b37be9fb195ab28b8efadbd0`. Repackaging the same source files requires registering the new archive digest before an independent execution.

Each reviewer uses greedy BF16 SDPA with a constrained JSON response, the full native chat input under the 4,096-token cap, and at most 256 generated tokens. An overlength input counts as a miss and stays in the denominator. The two registered checkpoints are authenticated from their config, tokenizer, and weight bytes. The independent model prompts share the same question and evidence rules. The original source and exact quotes stay on the owner system.
