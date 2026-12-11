# Can context break lexical ties while preserving count-based probability?

In the preceding experiment, learned contextual scores improved fitting and fell behind the count cache on development. This follow-up gives context a narrower job. It can redistribute mass among older positions with equal lexical evidence. It leaves the probability assigned to each evidence group fixed. The experiment finds room for a better tie-breaker, and the tested heads recover essentially none of it.

![The fit-side bounded oracle has room to improve. Actual gains from lexical, dot, and SiLU heads are near zero on archived development.](../demo/class-conserving-retrieval.png)

## A sharp ceiling under fixed class mass

A lexical class contains older positions with the same capped suffix depth and the same occurrence frequency at that depth. An order-four count cache gives each class a fixed amount of probability. If the class currently allocates a fraction r of its weight to positions emitting the correct continuation, an unconstrained target-aware oracle can raise that fraction to one. That requires at least one position in the class that emits the target.

The trained head uses a bounded logit correction. Two scores can differ by at most log 2, so the oracle for this actual bound increases the target fraction to at most 2r/(1+r). For example, if a class has probability 0.12 and gives one quarter of it to the target, it contributes 0.03. At the permitted extremes, a target-aware edit raises its share to 0.40, for a contribution of 0.048. The class still has total probability 0.12. [Five Lean identities](ClassMass.lean)

| Classes eligible for redistribution | Ambiguous token positions | Unbounded oracle gain | Oracle under the trained logit bound |
| --- | ---: | ---: | ---: |
| Strongest positive depth and frequency | 14.85% | 6.13 | 2.26 |
| All positive suffix-match classes | 37.84% | 77.65 | 11.38 |
| All eligible older classes | 100.00% | 103.17 | 13.21 |

The gains are millibits per byte on the 32 fit-side selection hosts. These are label-aware ceilings. The unbounded oracle also guided scope selection using a 25% interpolation toward the oracle probability. The strongest-only scope reached 1.94 millibits/byte on the 96 fitting hosts and missed the 2.00 requirement. The all-positive scope cleared it on both fitting partitions. Positive-depth ambiguity affected 37.05% of token positions on the separately opened archived development set.

## The learned models leave the ceiling unused

Train for 64 updates on 96 archived fitting hosts. Compare an age-only residual with matched rank-eight dot and SiLU projections of frozen contextual states. All retain the frozen local decoder, mixture gate, and class masses. Fit-side selection on the other 32 hosts picks how strongly to use each correction before scoring 128 separate archived development hosts.

| Compared with fixed counts | Development gain in millibits per byte |
| --- | ---: |
| Age-only residual | +0.006 [−0.007, 0.019] |
| Contextual dot | −0.008 [−0.039, 0.023] |
| Contextual SiLU | +0.0003 [0.0000, 0.0006] |

Intervals resample whole development hosts and average effects across the three paired checkpoint seeds. The SiLU correction was disabled by fit-side selection in two seeds. Even the undamped heads show no clear development advantage. The largest mean fit gain at the final update is 0.090 millibits/byte for dot. This separates room under the probability constraint from what the tested frozen representation, score parameterization and training objective actually learn. It leaves those potential explanations unresolved individually.

Neither head reaches the preregistered 2 millibit/byte gate against both counts and the age-only control. The December 10 tape remains sealed. The three HPG arrays completed all nine RTX 6000 tasks with zero Bala reservations. [Scope decision](CLASS_CONSERVING_ORACLE_RESULTS.json) · [Bounded ceilings](CLASS_CONSERVING_BOUNDED_RESULTS.json) · [Training and paired development results](CLASS_CONSERVING_FIT_RESULTS.json)
