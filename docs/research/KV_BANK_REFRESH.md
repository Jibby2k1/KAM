# Can a small attention bank adapt as the query changes?

Refreshing a 64-record shortlist from a larger archive recovers **52% of the ordinary later-layer prediction gain on web text** and **36% on Scottish audit reports**, up from **27% and 22%** with a fixed bank. The shortlist fits in 6 MiB. Refresh still needs the 71.9 MiB archive. Reweighting a summary that fits entirely in 6 MiB worsens both ordinary and conditional prediction on both panels. [Fixed-bank comparison](FIXED_KV_BANK.md)

![Prediction gain recovered by fixed, archive-backed and compressed older banks](../demo/kv-bank-refresh.png)

| Older memory policy | Web ordinary | Web older-absent | Scotland ordinary | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Fixed 64 exact records | +0.01597 | +0.00727 | +0.05398 | +0.00040 |
| Archive, refresh every 32 queries | +0.03015 | +0.01647 | +0.08991 | −0.00371 |
| Archive, refresh every 32 queries, admit up to 16 | +0.03047 | +0.01606 | +0.08681 | −0.00046 |
| Count-weighted key centroids | +0.00141 | −0.00103 | +0.01339 | −0.00708 |
| Reweight key centroids every 32 queries | −0.05084 | −0.06485 | −0.02789 | −0.07431 |
| Dynamic 64 exact records per query | +0.04893 | +0.02121 | +0.22690 | +0.01567 |
| Unrestricted later layers | +0.05823 | +0.02633 | +0.24638 | +0.02004 |

Each value is the reduction in next-token loss from native short context in nats/token. Higher is better. The conditional score normalizes over tokens absent from the compared older prefixes. Ordinary perplexity for short, fixed, refresh-32 and unrestricted was **9.930, 9.772, 9.635 and 9.368** on web and **13.758, 13.035, 12.575 and 10.754** on Scotland. Both panels were already open. They contain 23,680 and 8,192 ordinary targets and 9,391 and 2,263 conditional targets, respectively.

## What the update changes

With the frozen SmolLM2-1.7B checkpoint, the later twelve layers keep every recent causal link. Archive refresh uses attention from the preceding query chunk to select old records for the next chunk, with position zero pinned. It inspects all 767 archived positions per layer at each refresh. For the 32-query rule, that is **64,428 position inspections per window**. Capping admission at 16 cuts the volume of novel records by **35% on web and 38% on Scotland**. Both versions still reassemble the same 42 MiB of record payload across all refreshes in this implementation. These counts exclude common recent state and temporary workspace. They give no measured speedup.

On web, refresh-32 over the fixed bank gains **0.01417 [0.00943, 0.01959]** ordinary and **0.00920 [0.00524, 0.01357]** conditional nats/token. On Scotland it gains **0.03594 [0.00522, 0.07029]** ordinary and loses **0.00411 [0.00019, 0.00670]** conditional nats/token. Intervals are simultaneous over the registered contrasts within each panel, paired by host groups on web and council pairs on Scotland.

The archive-free consumer stores 63 mean key/value pairs, per-cluster counts and, for reweighting, one small per-head offset. Its persistent older state is **5.95 MiB**. Weighting by counts improves on unweighted key centroids on both outcomes in both panels. Reweighting the centroids from recent responses makes both scores worse, and fails the registered web advance rule. Holding its final-layer weights fixed and rotating the centroid values makes the loss worse again. On web, that rotation costs **0.02391 [0.01846, 0.03048]** ordinary and **0.03532 [0.02564, 0.04713]** conditional nats/token. Which values go with which keys still influences prediction inside the failed summary.

## When averaging is exact

If several records receive the same attention score, their combined contribution to the softmax denominator is the common weight times the count. Their combined numerator is that mass times their mean value. Adding the log count to the representative score and using the mean value therefore preserves the attention output exactly, coordinate by coordinate.

When weights vary within a cluster, even if its total mass is preserved, the error in its value contribution has the exact form
`sum((weight_i − reference_weight) × (value_i − mean_value))`.
This follows because the value deviations sum to zero. The identity isolates the interaction between variation in attention weights and variation in values. It also explains how a cluster can preserve attention mass yet distort the retrieved vector. Lean 4.23.0 checked all three identities with warnings treated as errors. The axiom audit found only the standard axioms. [Lean proof](MergeEqualKeys.lean) · [Axiom audit](MergeEqualKeys.audit)

The corrected HiPerGator array **55148423** completed both replays outside Bala. The initial array **55148066** stopped before scoring on a CUDA attention-mask dtype mismatch. The corrected execution changes mask dtype and storage alignment. Short, fixed, dynamic and packed-dense references match the prior per-window scores within 1e-6. [Web audit](kv-bank-refresh-web.json) · [Audit Scotland audit](kv-bank-refresh-scot.json)
