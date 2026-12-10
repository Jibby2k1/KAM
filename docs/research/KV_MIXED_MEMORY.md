# Do exact records and summaries work better together?

**A mixed bank improves prediction over centroid-only compression, but 64 exact records still predict better.** At the same memory ceiling, keeping 16 exact records and summarizing the rest improves ordinary prediction on both opened text panels. Choosing exact records by a geometric estimate of their influence gives no clear gain over popularity once choices are matched by age and group. [Previous selective-routing experiment](KV_SELECTIVE_ROUTING.md)

![Matched prediction comparisons and the share of prefix attention and leverage captured by exact records](../demo/kv-mixed-memory.png)

| Comparison | Web all tokens | Web older-absent | Scotland all tokens | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Leverage allocation vs centroid-only | +0.00526 [0.00265, 0.00836] | +0.00306 [−0.00022, 0.00733] | +0.01776 [0.01050, 0.02636] | +0.00446 [0.00080, 0.00857] |
| Leverage allocation vs matched popularity | +0.00017 [−0.00084, 0.00116] | +0.00008 [−0.00155, 0.00173] | +0.00031 [−0.00249, 0.00342] | +0.00167 [−0.00155, 0.00435] |
| Leverage allocation vs matched cyclic control | +0.00331 [0.00143, 0.00564] | +0.00120 [−0.00078, 0.00349] | +0.01289 [0.00560, 0.02142] | +0.00298 [−0.00308, 0.00986] |
| Leverage allocation vs exact64 | −0.00932 [−0.01329, −0.00571] | −0.00522 [−0.00974, −0.00071] | −0.02283 [−0.04196, −0.00907] | −0.00302 [−0.01436, 0.00881] |

Values are paired reductions in token loss in nats/token with simultaneous intervals. These are the same **23,680 / 9,391** ordinary and older-absent web targets from 160 host groups and **8,192 / 2,263** Scottish targets from eight council pairs. Ordinary perplexity for centroid-only, leverage mix, popularity mix, and exact64 is **9.916, 9.864, 9.867, 9.772** on web and **13.575, 13.336, 13.413, 13.035** on Scotland. The leverage rule fails the registered web advance gate. It improves over the symmetric two-representative summary on Scotland by **0.00779 [0.00242, 0.01381]** ordinary nats/token, with an unresolved web contrast.

## How the mixed bank represents the older prefix

Each later layer of frozen SmolLM2-1.7B keeps the first older record and 15 additional exact records. It groups the other records into 47 slots with key and value centroids and explicit multiplicities. Centroids are recomputed after removing the exact records. Empty groups carry zero mass. Each original record contributes once to the partition. The resulting packet is **5.91 MiB** across the later layers, versus **6.00 MiB** for exact64. Packet construction uses the older prefix, and the reader sees only the packet.

Popularity is mean native attention over the last 128 queries of the older prefix with causal eligibility. Leverage is the estimated squared shift in the attention read if a record were represented exactly instead of by its cluster mean. The age-and-group-matched popularity control selects the same count from each group and age interval as leverage. On web the exact records capture **33.1%** of the leverage proxy, compared with **31.0%** for matched popularity and **22.4%** for matched cyclic. On Scotland the corresponding shares are **30.6%, 28.3%, and 19.6%**. Matched popularity selects **84% / 82%** of the same non-anchor witnesses. Ordinary prediction improves over matched cyclic on both panels, while the additional estimated leverage over matched popularity has an unresolved prediction effect.

## A first-principles replacement identity

An attention read is a weighted sum divided by the total weight. Replacing one record changes the read by the added weighted deviation from the current read minus the removed weighted deviation, divided by the new total weight. The allocation proxy uses the centered contributions at older-prefix queries. The identity concerns the immediate read, while the experiment measures next-token loss through the full later stack. Lean also verifies that an exact witness plus the count-weighted mean of its disjoint remainder preserves the original value sum coordinate by coordinate. [Lean proof](ExactWitness.lean) · [Axiom audit](ExactWitness.audit)

HPG array **55152743** completed both deterministic replays outside Bala. An analytic CPU fixture checks exact reads when residual keys agree, all partition counts, empty residual slots, and matched quotas. All five frozen checkpoint controls reproduce their archived per-window scores exactly. [Web audit](kv-mixed-web.json) · [Scottish audit](kv-mixed-scot.json)
