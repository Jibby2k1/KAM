# Which omitted values account for the WikiSQL Flash gain?

Let $r$ be the value average under the protected route at a fixed query and head. For an omitted group $G$, let $m_G$ be its probability mass under dense attention and $v_G$ its conditional value average. If the omitted groups partition the complement of the route, the dense read differs from the protected read by

$$
\operatorname{read}_\text{dense}-r=\sum_G m_G(v_G-r).
$$

The retained values are unchanged. Adding the term for one omitted group transfers its dense weight from the retained mean to that group's value direction. At an equal dose $m$, comparing evidence and background removes the retained mean from the contrast, leaving $m(v_\text{evidence}-v_\text{background})$. These are identities on fixed query, key, and value inputs. Later layers may respond to an earlier intervention. [Protected shortlist identity](ProtectedShortlist.lean) · [Matched mass and disjoint group proofs](MatchedOmittedValue.lean) · [Axiom audit](matched-omitted-value-lean.txt)

## Fixed-route reconstruction

Use the same 16 opened WikiSQL monitor families and three reader checkpoints as the layer-band study. Keep every protected route fixed in the whole forward pass. In blocks 9–16, apply a float32 analytical correction to each stock protected suffix write and cast once. The decomposition reproduces the direct float32 dense-minus-protected difference with a maximum coordinate discrepancy of **0.0000044**. Zero correction and archived stock Flash and protected margins replay exactly.

| Intervention | Change in weakest gold margin, logits | Strict quartets | Irrelevant-edit drift |
| --- | ---: | ---: | ---: |
| Protected stock | 0 | 34/48 | 0 |
| Native dense suffix in blocks 9–16 | +0.319 [0.082, 0.609] | 37/48 | 0.121 |
| Restore the complete omitted write | +0.310 [0.069, 0.606] | 37/48 | 0.126 |
| Restore complete omitted write without the evidence group | +0.078 [−0.052, 0.236] | 35/48 | 0.087 |
| Restore only omitted evidence-block values | +0.210 [0.028, 0.480] | 36/48 | 0.097 |
| Restore only the exact gold-span values | +0.055 [0.022, 0.092] | 34/48 | 0.065 |

Removing the evidence-group term from the complete restoration costs **0.232 [0.028, 0.541]** logits in weakest margin. The complete analytical correction falls within **−0.009 [−0.024, 0.005]** logits of native dense suffix replacement. These are separate nonlinear forward passes, so the answer-level restoration effects need not add up even though the attention write decomposes exactly.

On the first matched-foil test, both omitted groups have mass in **12.1%** of query–head slots. The equalized intervention spends **0.164%** mean dense mass, versus **0.789%** for the raw evidence component. It gains **0.0075 [−0.0026, 0.0195]** logits over background and **0.0127 [−0.0049, 0.0355]** over the norm-matched direction permutation. Both miss the 0.10-logit rule. Intervals resample families with all three seeds paired. [Fixed-route results](WIKISQL_OMITTED_VALUE_RESULTS.json)

## Compare directions at the original evidence dose

![The full omitted write recovers most of the dense-suffix WikiSQL margin effect. Original-dose evidence clears both direction controls. The PG19 likelihood gain comes mainly from the complete omitted write.](../demo/omitted-evidence-values.png)

Use every other omitted position as the comparison reservoir wherever both groups have positive dense mass. At common support, apply the original evidence mass to each group's conditional value direction. This makes the question causal: how would the same amount of weight affect the answer if it carried different values? The common-support original dose preserves **73.4%** of the raw evidence mass averaged over the analysis. About **46.9%** of that matched evidence mass lies in slots where the comparison group originally had less mass, so those other-omitted directions are explicitly rescaled. The second control keeps the evidence delta's norm and permutes its coordinates.

| Contrast | Weakest-margin gain, logits |
| --- | ---: |
| Original-dose evidence vs other omitted values | +0.132 [0.031, 0.265] |
| Original-dose evidence vs norm-matched direction sham | +0.192 [0.022, 0.445] |
| Low-dose evidence vs other omitted values | −0.020 [−0.041, 0.001] |
| Difference between original- and low-dose evidence advantages | +0.152 [0.046, 0.298] |

The original-dose result passes the registered gate. Both original-dose contrasts clear the 0.10-logit aggregate minimum and are positive in every seed. The evidence arm's irrelevant-edit drift is **0.087**, below the 0.10 limit. It restores **37/48** strict quartets, compared with **35/48** for either control and **34/48** for protected stock. The low-dose contrast remains inconclusive. The result uses annotated evidence blocks on the opened WikiSQL families. It identifies a useful value direction given the correct location and leaves automatic discovery and held-source predictive benefit open. [Original-dose results](WIKISQL_OMITTED_DOSE_RESULTS.json)

## Ordinary next-token loss

Use 16 previously evaluated PG19 books, with one available sealed 4K window and its final 128 scored tokens per book. All arms see the same **2,048 targets per seed**. An inference-visible cue marks occurrences of the last four consumed tokens followed by an older historical continuation. Only **41 targets per seed** have a matching omitted position on at least one investigated head. Match the background age bin and the omitted attention mass at each query and head. Record all-token loss regardless of cue availability.

| Reader | All-target perplexity |
| --- | ---: |
| Full Flash | 12.261 |
| Protected | 13.668 |
| Restore all omitted writes in blocks 9–16 | 13.182 |
| Restore only the omitted lexical cue | 13.656 |
| Mass-matched lexical cue | 13.656 |
| Mass-matched background | 13.662 |
| Norm-matched direction sham | 13.671 |

Complete restoration gains **36.221 [21.063, 54.248]** millinats per token over protected, against **108.582 [70.913, 151.492]** for full Flash. The matched cue gains **0.418 [−0.006, 0.890]** over the equal-dose background and **1.077 [0.140, 2.494]** over the direction sham. It misses the requirement of a one-millinat gain over both controls. On the 41 available targets, the matched cue has 2.634 nats of loss versus 2.638 for background and 2.656 for protected. These subgroup means describe cue availability. [Book-paired results](PG19_OMITTED_CUE_RESULTS.json)

GPU arrays **55267166**, **55267433** and **55267232**, plus paired WikiSQL reducers **55267408** and **55267442**, all complete under UF DSI without Bala GPUs. The WikiSQL correction and its matched dose also pass an independent float64 reference on small inputs.
