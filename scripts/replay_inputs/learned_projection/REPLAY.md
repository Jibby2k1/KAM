# Reproduce the study

Stage the pinned corpus shard, SmolLM2 checkpoint, exact scanner and native tapes from the [frozen utility study](../frozen_pretrained_source_utility/). Stage the [contextual value study](../contextual_value_write/) alongside it, including its exact host and earlier temporal tapes, archived fit and feature receipts, and the unchanged copy-control checkpoints. Its launchers and public manifests describe acquisition and replay. Retain the same checkpoint/tokenizer digests.

The temporal tape uses the eight issue paths in its public receipt. Fetch and verify their raw XML using the supplied `temporal/RAW.sha256` manifest. The classic probes reuse the earlier published benchmark resources listed in `benchmark/BENCHMARK_LOCK.json`. It is sufficient to stage the exact parquet and JSONL files listed there.

The main launchers use separate prior, predecessor and study roots on HiPerGator. Use `stage.sbatch` to prepare web and dated tapes, form the learning basis, validate causal capture and capture four roles. Use `fit.sbatch` for the six paired basis-by-seed fits, and `score.sbatch` to seal validation and apply the frozen web and dated scores. `benchmark/bench.sbatch` applies the same fixed predictors to the older subset rows, and `predictive_geometry/measure.sbatch` checks the state-to-output calculation on opened validation only.

For aggregate and visualization replay, decompress the six `receipts/fits/*.json.gz` files before invoking `plot.py receipts learned-state-transfer.png`. The decompressed bytes have the exact hashes in the fit seal. Archived copy weights remain unchanged.

The first fit attempt stopped before checkpoint selection at an overly tight equality check between two batched frozen logit evaluations. In the replacement, all write policies share the recomputed baseline and the discrepancy is audited against a 0.0001-nat absolute limit. The observed held maximum is 0.000058 nats. The documented practical margin is 0.002 nats. Training schedule, data, candidates and decision criteria are unchanged.
