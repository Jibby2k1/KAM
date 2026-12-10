# What does averaging erase from attention memory?

A small correction that preserves **how keys and values vary together** improves predictions over plain averaging and over shuffled key–value factors on two opened text panels. It still loses to a bank of 64 exact records at the same older-state budget. In full-dimensional measurements on the web panel, the correction reduced older-read error in **381 of 384 layer–head combinations**, yet increased the pooled error by **0.6%** at the scored positions. A few final-layer heads account for most of this discrepancy. [Previous memory-bank experiment](KV_BANK_REFRESH.md)

![Head-by-head changes in older-read error alongside paired next-token loss effects](../demo/kv-moment-geometry.png)

## What the experiment changed

In frozen SmolLM2-1.7B, each of the last 12 layers groups 767 old records into 32 clusters, one of which holds the first record alone. Each cluster retains its mean key, mean value and count. Each non-singleton also stores one rank-one key–value covariance factor. For query (q) and key/value deviations (Delta k_i,Delta v_i), the leading correction to the cluster's attention read is the mean of ((q^mathsf{T}Delta k_i)Delta v_i), including the model's usual head scale. The two factors approximate this correction without revisiting those old records at read time. The read keeps every recent causal link and leaves attention weights unchanged at the edited layer. Packing is offline and uses the full archive. The persistent older packet uses **5.91 MiB** versus **6.00 MiB** for 64 exact records.

Shuffling value factors across the 31 non-anchor groups preserves their multiset, key factors, and incoming weights under a final-layer-only intervention. Whole-stack interventions can change subsequent queries. Target likelihoods use 23,680 web tokens across 160 host groups and 8,192 Scottish audit-report tokens across eight council pairs. The older-absent subset contains 9,391 and 2,263 targets respectively. Higher gain indicates lower loss. Intervals are simultaneous within each panel.

| Full later-stack moment versus | Web all tokens | Web older-absent | Scotland all tokens | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Same 32 clusters, means only | +0.00359 [0.00243, 0.00480] | +0.00261 [0.00099, 0.00431] | +0.00837 [0.00563, 0.01077] | +0.00449 [0.00272, 0.00614] |
| Shuffled value factors | +0.00372 [0.00256, 0.00503] | +0.00326 [0.00136, 0.00525] | +0.00704 [0.00414, 0.01046] | +0.00242 [0.00103, 0.00386] |
| 64 exact records | −0.01503 [−0.02065, −0.01020] | −0.00867 [−0.01484, −0.00291] | −0.04078 [−0.06151, −0.02604] | −0.00737 [−0.01915, 0.00409] |

These are nats/token. Ordinary perplexity is **9.920 / 13.578** for the moment arm, **9.956 / 13.692** for the 32 centroids, and **9.772 / 13.035** for 64 exact records, on web and Scotland respectively. The comparison against 63 weighted centroids is unresolved on both panels. The final-layer-only comparison to its shuffle is also unresolved. The moment arm fails the prespecified web advance rule because it misses the 0.005 nats/token noninferiority margin against 64 records. None of these replays opens a fresh source.

## The small-deviation approximation has a visible failure mode

At fixed queries from the unrestricted native trajectory, the median head removes **10.8% / 9.9%** of the centroid read's squared error at the scored positions. When errors are pooled over all heads, the change is **−0.6% / +1.1%** in gain units. Two final-layer heads, numbered 10 and 15 in the figure's one-based indexing, contribute squared-error increases equal to **5.6% / 5.2%** of all centroid error on the web and Scottish panels. In head 10, within-cluster score deviations have RMS **11.8 / 12.5 logits**, compared with **1.94 / 2.19 logits** when pooled over all layer–head combinations. That is far outside the small-deviation regime for the first-order approximation. This concentration is descriptive and does not yet establish that those heads cause the prediction deficit.

## Appending observations changes the geometry

For two groups of sizes (n,m), the exact combined centered key–value moment is the sum of their centered moments plus
(rac{nm}{n+m}(ar{k}_A-ar{k}_B)(ar{v}_A-ar{v}_B)^mathsf{T}).
The extra term is the variation between the two groups. Even if each group has zero internal covariance, joining them can create a nonzero moment. Lean verifies the identity for each key/value coordinate pair. The identity holds for full moments. A fixed-rank truncation can lose part of the update. [Lean proof](MergeCrossMoment.lean) · [Axiom audit](MergeCrossMoment.audit)

HiPerGator array **55149111** passed the analytic CPU fixture and completed both replays on non-Bala RTX 6000 GPUs. Short, exact-64 and unrestricted later-layer controls reproduce their archived window scores. The repeated 63-centroid control differs on one web window, by about (10^{-6}) ordinary and (1.8	imes10^{-5}) conditional nats/token when pooled. Using the prior centroid scores yields the same descriptive interpretation, and the registered advance rule does not depend on that control. [Web audit and head geometry](kv-moment-web.json) · [Scottish audit and head geometry](kv-moment-scot.json)
