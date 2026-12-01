# E164 LAMBADA likelihood stage

The source receipt fixes all 5,153 original rows and 6,494 target tokens. The full and local conditions use the same left-padded teacher-forced input IDs, no chat or BOS insertion, true unpadded positions preserved within the shared physical carrier, and deterministic B8 formation inside width buckets. Use the context tokens and all gold target subtokens before the final target only. Scoring the first target uses the context's last position. Each subsequent target uses the preceding gold subtoken position.

Both timed conditions use an explicit four-dimensional Boolean backbone mask to keep mask shape and backend treatment matched. For each dot adapter layer, the original hook receives a Boolean key-validity mask and applies its ordinary physical causal restriction. The local key mask excludes context keys before the last 32 real context tokens in every layer. Previous target subtokens remain eligible as they become causally available. The KAM read traces remain token-local. The original two-dimensional full mask is a generated reference check. No whole-test stock bit equivalence is claimed.

Gather only the target predecessor hidden states and project the complete vocabulary at those locations. Use FP32 logsumexp minus the gold logit and exact first-index argmax. Count final-word accuracy only if every target token matches its greedy prediction. The mean per-word negative log-likelihood uses the sum of target-subtoken losses per document. The separate per-target-token denominator includes all 6,494 tokens.

## Isolated execution

The source-only stage contains no native tokens. Supply the committed private held wire separately by absolute path. Keep the private component map for local grading. The launcher uses one Joel RTX PRO 6000, original offline PyTorch BF16/SDPA, the registered historical model, seven exact assignments, and a one-hour allocation.

```sh
cd "$REMOTE_STAGE"
sha256sum -c SOURCES.sha256
sbatch lambada_context.sbatch "$REMOTE_STAGE" "$REGISTERED_LLAMA" "$PRIVATE_HELD_WIRE"
```

Preflight uses only the public shape receipt. Each checkpoint runs generated ragged mask, closure and stock/dense projection canaries. The GPU requires exact local target-logit bits under hidden-prefix mutation, visible response on the full positive control, exact greedy outcomes against the dense head, and an independent FP32 likelihood reduction. The preflight times both modes in conservative B8 shapes using the largest target-token count in each bucket. It records a warm run and two measured repetitions for each shape and mode. Multiply the worst measured mode timings in each bucket by its rounded-up native batch count. Add repeat loads, unloads and measured result-file flushes. The 50-minute projection includes measured preflight time, 20% future-work headroom and 120 seconds to close. The limit is 80 GiB for observed allocated or reserved memory. A 58-minute application guard protects the one-hour allocation. A failed gate does not open the held wire.

## Aggregate scoring

After all seven complete outputs are sealed, grade in the separate private workspace with the exact group-map pin already in the source receipt. Report full and local per-checkpoint scores, the single/multiple target-token strata, and the original context-width strata. The short-context stratum is empty in this source. Cross 8,192 resamples of exact normalized duplicate groups and the three paired seeds. Preserve sample-level token denominators. The public grade omits all per-row IDs, scores and group keys.

```sh
python -B grade_local.py --run "$AUTHENTICATED_PRIVATE_RUN" \
  --source-receipt source-receipt.json --groups "$PRIVATE_GROUP_MAP" \
  --expected-score-seal "$KNOWN_SCORE_SEAL_SHA256" --output "$NEW_AGGREGATE"
```

The CPU fixture uses actual tiny Transformers Llama SDPA and an independently written all-layer masked hook. The separate grading fixture checks teacher-forced denominators and grouped resampling. Neither opens a native token or group file. Production GPU canaries, timing and scores remain unmeasured until the stage runs.
