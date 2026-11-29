# Can position-diverse training make the router follow the bridge?

The 512-token bridge shift reduced 8K all-head route coverage from 99.66% to 24.76%. Endpoint-only coverage lost 12.97 points under the same edit. This follow-up varies position in both training arms while holding the reader, supervision labels and text exposures fixed. [Measured bridge shift](DIRECT_ROUTE_POSITION_TEST.md#hpg-result)

Rebuild the 128 original 4K HotpotQA training pairs from their pinned source and verified earlier-bridge offsets. Move the whole labeled earlier passage using an exact token permutation. For each seed, balance the shifts 0, 128, 256, 384, 640, 768 and 896 within both linked strata using a deterministic question-ID ordering. Keep the same position in the two answer orders and in both training arms. This excludes the test intervention of 512 tokens. The gold route blocks move with the annotation. The fit keeps every question, token multiset and endpoint suffix, the PG-19 batches, frozen Flash teacher, learning rate and 0.25 endpoint coefficient. Cross direct route weights 0 and 0.1 with the same three seeds, after matched three-step pilots.

Evaluate under Flash and protected attention on the locked second 2Wiki panel with the early and shifted layouts at 4K and 8K. Measure actual bridge hits over the original layer and head set, mirrored endpoint accuracy, and held-out PG-19 perplexity. Use the existing fixed-placement checkpoints as the historical fit controls. No checkpoint selection uses the held-out positions.

The primary routing diagnostic is the change in shifted 8K bridge-hit fraction relative to the original all-head route fit. Credit a practical recovery if the increase is at least 15 points, the paired 95% question-family interval is above zero, and at least two seeds improve. Compare the route-trained shifted endpoint accuracy with the position-diverse endpoint-only control. Report noninferiority only if the lower paired confidence bound exceeds −5 points. Treat recovery of routing and recovery of downstream choice as separate outcomes.

## Input audit

HPG CPU job 53270716 verified all 128 original training questions, both A/B orders and each allowed shift. Every new input preserved the exact token multiset and endpoint suffix. The original anchor block labels agreed with the independent earlier audit. [Frozen token spans and seed assignments](../../results/general_benchmarks_evidence_loss/route-position-training.json)
