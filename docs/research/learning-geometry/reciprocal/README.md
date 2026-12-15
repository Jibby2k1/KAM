# Which weights does each model prefer?

Two models learned on the same text. One kept the original sequence of query corrections. The other got a replacement throughout training. At the end, we gave each model both sets of weights, keeping everything else frozen.

**On familiar sources, both preferred their own weights in 14 of 16 comparisons. On external sources, zero of 16 passed that test.** The main change was in the original model. On Kubernetes, both models actually preferred the replacement in all four first-layer comparisons.

![Costs of switching weights for each model and source](reciprocal.png)

Read each blue and orange pair together. Positive means a model did better with the weights it trained with. The left triangles show a reliable benefit from switching. Empty markers indicate uncertainty. The 32 tests share data and training runs.

| Source | Both prefer their own | Mean cost of switching the original model | Mean cost of switching the edited model |
|---|---:|---:|---:|
| Reuters | 8/8 | +2.058 | +1.711 |
| BillSum | 6/8 | +2.911 | +1.574 |
| Europe PMC | 0/8 | −0.856 | +1.411 |
| Kubernetes | 0/8 | −1.728 | +1.763 |

Costs are millinats per target averaged over four edits and two feature orientations. The first-layer swap and both within-layer shuffles cleared the familiar-source rule across both orientations. The two unresolved BillSum cases involved borrowing in layer two. On the external samples all 16 original-model means favored switching, with only the four first-layer Kubernetes comparisons clearing the negative threshold.

## A worked example

Take BillSum, random perpendicular features, and a readout borrowed from the second layer for the first. The readout is the matrix combining the bends in a query, before the query scores keys.

| Training assignment | Perplexity with original | Perplexity with replacement | Cost of switching, millinats per target |
|---|---:|---:|---:|
| Original | **17.1194** | 17.1800 | +3.531 [1.875, 5.184] |
| Replacement | 17.1619 | **17.1337** | +1.640 [0.661, 2.983] |

Adding these two costs gives +5.171 [4.041, 6.387]. All 16 starts agreed on each sign. Both models prefer their training assignment even though the lowest perplexity comes from the original model. This distinction matters for pretraining. Learning to accommodate a change is different from improving predictions.

## Where did the preference change?

After inspecting the main results we compared the two pairs of sources directly. The cost of switching the original model fell by **3.777 [3.105, 4.453]** millinats from familiar to external text. For the edited model the estimated decline was **0.056 [−0.462, 0.564]**. The sum of the two costs fell by **3.833 [3.423, 4.265]**, with all 16 starts agreeing. The asymmetry explains why the earlier one-sided restoration test looked so consistent across sources.

[Exploratory contrasts](shift.csv) give each source equal weight within its pair and average over edits and orientations. We kept starts paired across all sources, independently resampled groups within sources and used 100,000 draws (PCG64 seed 979203). We adjusted this separate three-test family with tails 0.025/3 and required 13 of 16 signs. Two implementations agreed on every draw within 10⁻⁹ millinats. These contrasts condition on four previously examined sources. They cannot tell us how often the pattern occurs across new sources.

## A preference reversal has two explanations

Imagine two decoders predicting from just three words. Both give the correct word 40%. The first splits the rest 50% and 10%, the second 10% and 50%. Apply the same factors (1, 2, ½) to both distributions, then normalize.

| Distribution | Right word | Amber | Purple | Right word after edit |
|---|---:|---:|---:|---:|
| A | 40% | 50% | 10% | 40 / 145 ≈ 27.6% |
| B | 40% | 10% | 50% | 40 / 85 ≈ 47.1% |

A prefers its original predictions. B prefers the edit. Yet the edit is identical in logit space. It adds log 2 to amber and subtracts log 2 from purple. Competition between the alternatives is enough to reverse the effect.

In general, take starting probabilities p and q on the observed word. Apply the same positive multipliers to the vocabulary in both models. Call the observed word’s multiplier w, and the two normalizers Z and U. After editing, the probabilities become pw/Z and qw/U. The difference between the two changes in negative log probability is

    [−log(pw/Z) + log p] − [−log(qw/U) + log q] = log Z − log U.

The target multiplier cancels as an explicit term. It can still affect both normalizers. Real decoder edits may also change the logits differently in the two models. The example proves that an interaction in loss alone cannot distinguish these mechanisms.

[Try the example](https://www.raulv.dev/KAM/results.html#reciprocal) · [Lean proof](Tilt.lean) · [Axiom check](Tilt.log)

## What the four scores tell us

| Training history | Score with original | Score with replacement |
|---|---:|---:|
| Original | a | b |
| Replacement | c | d |

The original model prefers its training assignment if b−a is positive. The edited model prefers its assignment if c−d is positive. Their sum I measures the interaction. It is zero exactly when each loss can be written as a row cost plus a column cost. To see why, set the row costs to a and c, and the column costs to 0 and b−a. The fourth entry is correct if and only if d = c+b−a.

A positive interaction can arise when only one model prefers its own assignment. That is why we test both simple effects too. If the two replacement losses change by at most e and f, the interaction changes by at most e+f. Equal energy alone supplies no such loss bound.

[Four Lean statements](Reciprocal.lean) · [Axiom check](Reciprocal.log). Lean 4.23.0 checked all six results with warnings treated as errors. The algebra applies to the stated assumptions and makes no claim about convergence.
## How the comparison works

We repeated the [layer placement experiment](../layer-placement/) with one missing evaluation added. The original model G plays back a sequence of learned query corrections. A second model gets a replacement in one of two layers throughout training. Borrowing (S) copies from the other layer. Shuffling (R) rotates the assignments within a head in the same layer. The number denotes the receiving layer. The readout combines absolute values of two projections. Their axes are random perpendicular (O) or diagonal (P).

The replacement was scaled every update on one training batch in the edited model. At evaluation both models received exactly the same original and replacement matrices. No scale was refitted. Batch 97 supplied an additional energy check for each model. This batch was also training data. We verified exact recovery after undoing the edit and checked every archived array from the previous runs.

We used 16 paired starts, two orientations, 512 updates of 32 windows with 150 targets each, and 2,457,600 target exposures per fit. Each two-block decoder has 96 channels. Training used Reuters and BillSum. The evaluation samples were previously examined. Reuters and BillSum each contributed 512 windows resampled individually. Europe PMC contributed 256 windows in six journals and Kubernetes 100 windows in 82 groups. Six journals give limited information about transfer.

For each sample we independently resampled starts and groups with replacement, preserving all pairings across edits. We used 100,000 draws with PCG64 seeds 972431 through 972434 in Europe PMC, Kubernetes, Reuters and BillSum order. Intervals use percentile tails of 0.025/96. Extreme percentiles are sensitive to resampling noise. A positive decision requires a positive lower endpoint and agreement in at least 13 of 16 starts. Reciprocal preference requires both costs and their sum to pass. A domain claim requires both orientations on both samples in the domain for the same edit and layer. The tests share models and data.

[Scores](means.csv) use G, GwithS1, S1t and S1 for a, b, c and d in the first-layer borrowing example. Perplexity is exp(mean negative log likelihood). [Adjusted comparisons](gates.csv) give b−a, c−d and their sum in millinats per target. [Training batch energy](energy.csv) gives replacement over original for the original model G and edited model E. [Check the point estimates](check_table.py) with Python 3 or [render the figure](chart.py) with NumPy and Matplotlib. These aggregate checks cannot reproduce the underlying runs or bootstrap intervals.

All 25 single-GPU jobs finished in 1,767 allocated GPU seconds. All 32 replay bundles matched the archived arrays. Independent analysis reproduced the 104 metric rows and 96 paired contrasts. The replacement-to-original energy ratios on the extra training batch ranged from 0.962 to 1.064 in G and 0.945 to 1.043 in E. The endpoint matrices were identical across hosts, while their inputs could differ.

The earlier restoration analysis adjusted over 48 tests. The new family covers 96 tests with different resampling draws. The same 32 edited-model point estimates remain positive, with 28 clearing this rule compared with 30 previously. Both readings reuse the same evidence.
