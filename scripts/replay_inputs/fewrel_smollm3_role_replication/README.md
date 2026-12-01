# Frozen SmolLM3 on FewRel role wording

This study scores the two literal A/B next tokens from the original BF16 SmolLM3-3B checkpoint with its registered chat template and extended thinking disabled. Generic wording, explicit role phrases, and complete assignments share the same frozen model, source sentences, candidate mentions, and evaluation. The generated checkpoint comparison changes model family, pretraining, and chat templating together. A size-only effect would require controlling these additional changes. [Reader protocol](reader-protocol.json) · [Pinned model](model-lock.json)

## Generated capability gate

The same ten authored pairs give these pooled complete-pair results.

| Wording | SmolLM2-1.7B | SmolLM3-3B |
| --- | ---: | ---: |
| Generic | 0/10 | 0/10 |
| Explicit role phrase | 2/10 | 10/10 |
| Complete assignment | 1/10 | 6/10 |

The SmolLM3 gate required at least one arm to solve six pooled pairs. The generated projection check reproduced eight A/B logit elements bitwise for its tested quartet. [SmolLM2 generated comparator](../fewrel_native_prefix/prompt_role_repair/generated-gate.json) · [SmolLM3 generated result](../../../results/general_benchmarks_evidence_loss/ld-fewrel-smollm3-role-generated.json)

## Fresh natural pairs

The locked selection excludes the prior 96 source pairs and contains 16 fresh pairs in each of three primary families and 16 separate kinship pairs. The authors' training corpus supplies the sentences and human-reviewed semantic directions. Each pair contains opposite mention orders. The reader sees the sentence, directed relation text, requested role, and candidate spans. The sealed labels are opened after scoring. [Parent source and scope](../fewrel_role_source/README.md) · [Selection seal](../fewrel_native_prefix/prompt_role_repair/input-seal.json)

| Wording | Creation | Institution | Place | Primary pooled | Kinship pooled | Strict unpooled, all 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Generic | 0/16 | 0/16 | 0/16 | 0/48 | 0/16 | 0/64 |
| Explicit role phrase | 15/16 | 8/16 | 8/16 | 31/48 | 12/16 | 0/64 |
| Complete assignment | 14/16 | 5/16 | 2/16 | 21/48 | 4/16 | 6/64 |

A pooled correct pair requires a strictly positive gold-aligned mean margin over four views for each of its two sentences. The strict unpooled endpoint requires a positive gold-aligned margin in every raw view of both sentences. The explicit role phrase improves pooled primary pair exact match by **64.58 percentage points** over generic wording, with a conditional paired 95% interval of **[52.08, 77.08]**. Assignment improves it by **43.75 points [33.33, 54.17]**. Resampling is by paired sentences within fixed families. Raw binary NLL, physical slot counts, pooled mention order, and strict endpoint counts are in the aggregate. [Fresh natural result](../../../results/general_benchmarks_evidence_loss/ld-fewrel-smollm3-role-natural.json)

## Retrospective view reduction

All four single views and six two-view averages reuse the already collected logits. On the explicit-role arm the best two-view pair reaches **30/48** versus **31/48** for four views. The gap is **−2.08 points [−16.67, +12.50]**. Its lower bound misses the **−5-point** retrospective qualification rule, and every other two-view version of this arm misses the rule as well. Some two-view variants of the weaker generic and assignment arms pass relative to their own four-view results. These are reused-panel screening results. Separate batch-shape numerical parity and latency measurements are needed to assess a serving policy. [View protocol](view-protocol.json) · [Retrospective result](../../../results/general_benchmarks_evidence_loss/ld-fewrel-smollm3-role-views.json)

## Replay

The publication verifier needs Python 3.11 and the Git checkout. The scoring replay uses NumPy, MLX 0.32.5, MLX LM 0.32.2, and Apple Metal. The sealed scorer runs offline after asset acquisition. The asset downloader retrieves the pinned public checkpoint into a private directory and verifies original shard and companion-file hashes. The model needs a little over 6 GB of checkpoint storage. [Asset receipt](verified-assets.json)

```sh
package=scripts/replay_inputs/fewrel_smollm3_role_replication
python3.11 -B "$package/verify_public.py"
python3.11 -B "$package/fetch_model.py" --manifest "$package/model-lock.json" --model "$PRIVATE_MODEL"
python3.11 -B "$package/replay.py" canary --model "$PRIVATE_MODEL" \
  --metadata "$FEWREL_SOURCE_REPLAY/pid2name.json" --output "$PRIVATE/gate.json"
```

Materialize the verified author training inputs using the [source replay](../fewrel_role_source/README.md) and [reader split recipe](../fewrel_role_transfer/README.md#reproduce). Use a fresh, private output directory outside the repository. The selection command reconstructs the prior exclusion panel from the published algorithm and verifies its commitment, then reproduces the fresh selection. The scoring stage admits the passed generated gate and uses the blind natural reader input. The aggregate stage opens the separate labels after verifying the score receipt.

```sh
python3.11 -B "$package/replay.py" select --splits "$READER_SPLITS" --output "$PRIVATE/blind"
python3.11 -B "$package/replay.py" score --model "$PRIVATE_MODEL" --blind "$PRIVATE/blind" \
  --gate "$PRIVATE/gate.json" --output "$PRIVATE/scored"
python3.11 -B "$package/replay.py" aggregate --splits "$READER_SPLITS" --blind "$PRIVATE/blind" \
  --scored "$PRIVATE/scored" --output "$PRIVATE/aggregate"
```

With authorized access to the exact original private score folder, replace `aggregate` with `verify-original` and omit `--output` to reconstruct the two published natural aggregates byte for byte on CPU. A new inference replay has its own timing and score receipt. Checkpoint tensors, source rows, prompt records, and individual scores belong in private scratch.
