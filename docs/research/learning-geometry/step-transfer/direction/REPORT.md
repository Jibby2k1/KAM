# Which part of AdamW helps on another batch?

[Protocol](PLAN.md) · [Model and replay checks](analysis.log) · [Aggregates](results.json)

![Direction study](direction.png)

## Design

Each of nine paired starts per architecture follows the original 512 AdamW updates. At 48 points, each branch starts from the same model and sees the same data. We score 32 windows on the update batch, 32 on the next FineWeb batch before training on it and 32 on C4. Each C4 group appears at one probe time, shared across trajectories. This gives 1,536 distinct C4 window indices per run. These sources have been opened before. Estimates are conditional on one training stream. After each probe, restore ordinary AdamW. No branch trains through the next step.

Let A be the logit change on the observed token minus its mean under the starting distribution. K is KL from the starting to the updated distribution. Their difference is exactly the gain in log probability. Tables give millinats per target, averaged first over targets in a batch, then over probe steps and starts. Positive gain means lower loss.

## Matched directions

Gradient uses the clipped gradient. Moment uses the updated first moment. Scaled gradient uses Adam’s diagonal denominator with the current gradient alone. History uses the first moment before seeing this batch. Stale history takes it from 32 steps earlier. Both use the current denominator, which still includes the current gradient. Each direction has the same global parameter displacement norm before adding the shared decay term. Tensor matching instead fixes each parameter tensor’s displacement norm separately. Cosine compares the non-decay displacement with Adam’s. Equal parameter norm need not mean equal KL.

| Model | Direction | Cosine | Current gain | Next A | Next K | Next gain | C4 A | C4 K | C4 gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dot | AdamW | +1.0000 | +11.0135 | +2.6357 | +1.3253 | +1.3104 | +2.4058 | +1.3028 | +1.1030 |
| Dot | Gradient | +0.2334 | +25.3178 | +13.4952 | +26.8863 | -13.3911 | +12.6024 | +26.1972 | -13.5948 |
| Dot | Moment | +0.5504 | +11.8083 | +5.5559 | +11.7620 | -6.2060 | +5.7351 | +11.5499 | -5.8148 |
| Dot | Scaled gradient | +0.4373 | +29.5856 | +7.3139 | +5.4296 | +1.8843 | +6.6350 | +5.2940 | +1.3410 |
| Dot | History | +0.9385 | -1.2812 | -0.0261 | +1.1589 | -1.1850 | +0.0020 | +1.1500 | -1.1480 |
| Dot | Stale history | +0.4501 | -0.0442 | +0.6703 | +0.7241 | -0.0539 | +0.7777 | +0.7150 | +0.0627 |
| Dot | Tensor-matched gradient | +0.4539 | +29.1970 | +6.0228 | +3.3770 | +2.6457 | +5.4417 | +3.3053 | +2.1364 |
| Radial | AdamW | +1.0000 | +11.0362 | +2.3993 | +1.1744 | +1.2250 | +2.1894 | +1.1582 | +1.0312 |
| Radial | Gradient | +0.2339 | +27.4725 | +12.8486 | +24.0075 | -11.1589 | +11.9350 | +23.5524 | -11.6174 |
| Radial | Moment | +0.5547 | +12.7933 | +4.9198 | +10.1155 | -5.1958 | +5.0845 | +10.0002 | -4.9157 |
| Radial | Scaled gradient | +0.4356 | +29.9517 | +6.9364 | +4.8331 | +2.1033 | +6.2548 | +4.7417 | +1.5131 |
| Radial | History | +0.9379 | -1.3586 | -0.1357 | +1.1179 | -1.2536 | -0.0836 | +1.1103 | -1.1939 |
| Radial | Stale history | +0.4458 | -0.0234 | +0.5576 | +0.6606 | -0.1030 | +0.6815 | +0.6566 | +0.0249 |
| Radial | Tensor-matched gradient | +0.4524 | +29.4200 | +5.7631 | +3.0639 | +2.6993 | +5.1802 | +3.0187 | +2.1615 |

## Prespecified tests

Momentum compares Adam with the scaled gradient. Diagonal compares Adam with the scalar-scaled moment. Current compares Adam with matched history. Recency compares matched history with stale history. Positive favors the first branch. Lower bounds use 20,000 paired draws of 12 four-probe time blocks with one-sided family correction over 16 tests. A pass also requires a positive effect at every start. Temporal dependence can extend past block boundaries. The range deletes one block at a time.

| Contrast | Model | Probe | Gain difference | Lower bound | Worst start | Deletion range | Pass |
|---|---|---|---:|---:|---:|---:|---|
| Momentum | Dot | Next | -0.5739 | -1.9619 | -0.7981 | -0.9262 to -0.3329 | No |
| Momentum | Dot | C4 | -0.2380 | -1.5606 | -0.5740 | -0.6747 to +0.0092 | No |
| Momentum | Radial | Next | -0.8784 | -2.0881 | -1.3024 | -1.1495 to -0.6492 | No |
| Momentum | Radial | C4 | -0.4819 | -1.6921 | -0.9953 | -0.8352 to -0.2628 | No |
| Diagonal | Dot | Next | +7.5164 | +2.2630 | +6.4330 | +6.0033 to +8.1894 | Yes |
| Diagonal | Dot | C4 | +6.9178 | +2.1524 | +6.2250 | +5.8269 to +7.5534 | Yes |
| Diagonal | Radial | Next | +6.4207 | +2.0785 | +5.0172 | +5.0152 to +6.9952 | Yes |
| Diagonal | Radial | C4 | +5.9469 | +2.0125 | +4.9031 | +4.9100 to +6.4895 | Yes |
| Current | Dot | Next | +2.4954 | +1.0599 | +2.2648 | +2.1793 to +2.7073 | Yes |
| Current | Dot | C4 | +2.2510 | +0.9200 | +2.0495 | +1.8902 to +2.4545 | Yes |
| Current | Radial | Next | +2.4785 | +1.0257 | +2.2091 | +2.1565 to +2.6898 | Yes |
| Current | Radial | C4 | +2.2251 | +0.9055 | +1.8950 | +1.8794 to +2.4232 | Yes |
| Recency | Dot | Next | -1.1311 | -2.1771 | -1.4084 | -1.2468 to -0.8872 | No |
| Recency | Dot | C4 | -1.2107 | -2.6889 | -1.7252 | -1.3455 to -0.8807 | No |
| Recency | Radial | Next | -1.1506 | -2.2186 | -1.3817 | -1.2677 to -0.9348 | No |
| Recency | Radial | C4 | -1.2188 | -2.6120 | -1.4282 | -1.3470 to -0.9342 | No |

## How much of the actual step comes from each part?

This descriptive decomposition retains the real component magnitudes. Hold the denominator and weight decay fixed. Split the first moment into 0.1 times the current clipped gradient and 0.9 times the previous moment. For the current component, average its gain when added first to decay alone and its gain when added last to the carried component. Reverse the order for the other component. This two-player Shapley allocation divides the interaction equally. The two shares plus decay recover the measured AdamW gain. A share can be negative. The calculation assigns no share of the denominator itself.

[Lean](../Attribution.lean) checked the sum, difference, linearity, negative share criterion and alignment versus cost tradeoff. [Axiom audit](../Attribution.audit). These algebraic identities do not prove empirical transfer.

| Model | Batch | Current A | Current K | Current gain | Carried A | Carried K | Carried gain | Decay | Total gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dot | Current | +12.46229 | +0.56619 | +11.89610 | -0.10224 | +0.77725 | -0.87949 | -0.00307 | +11.01354 |
| Dot | Next | +2.65230 | +0.53600 | +2.11630 | -0.01402 | +0.78931 | -0.80333 | -0.00260 | +1.31038 |
| Dot | C4 | +2.39902 | +0.51950 | +1.87952 | +0.01011 | +0.78330 | -0.77319 | -0.00336 | +1.10297 |
| Radial | Current | +12.43733 | +0.47141 | +11.96592 | -0.20749 | +0.71910 | -0.92659 | -0.00308 | +11.03625 |
| Radial | Next | +2.51526 | +0.43968 | +2.07557 | -0.11329 | +0.73469 | -0.84799 | -0.00263 | +1.22496 |
| Radial | C4 | +2.26026 | +0.42845 | +1.83180 | -0.06755 | +0.72979 | -0.79733 | -0.00331 | +1.03116 |

## Decision

The diagonal and current contribution each passed all four checks. When the updated first moment was rescaled by a single scalar, it moved probabilities far more than AdamW at the same parameter length. Its average gain on the next FineWeb batch was negative with both architectures. In dot attention the scalar version increased alignment by 2.92 millinats relative to AdamW, but added 10.44 millinats of KL cost.

Momentum and recency did not pass. The point estimates favor the scaled current gradient over AdamW and stale over recent history. The preregistered tests were one-sided in the other direction. The negative means do not establish a reverse directional claim. The tensor-matched alternative is exploratory. The carried first moment's negative share could reflect prior steps already having used that direction. The study cannot tell whether the history is useful over longer trajectories.

All 54 checkpoint hashes matched. Ordinary current and next scores matched the earlier replay. Maximum relative norm deviation among the seven matched branches was below one part per million. [Independent verification](audit.log).
