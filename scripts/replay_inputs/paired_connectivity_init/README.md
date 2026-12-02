# Observed sign geometry and rank-one initialization

This generated experiment changes the starting factors while holding the signed observation graphs, training objective, rank and Adam updates fixed. It uses 24 new paired seeds. The sign chart comes only from observed edge labels. The full alignment arm sets the factor signs to that chart and keeps each random magnitude. The weaker arm adds a fixed chart-aligned vector and renormalizes each factor side to the original norm. The placebo permutes those chart signs within each observed component and uses the same nominal bias and normalization.

| Connected-graph initialization | Held cross accuracy at start | At 2,000 updates | Mean final training loss |
| --- | ---: | ---: | ---: |
| Random | approximately 50% | 50.20% | 0.09981 |
| Weak permuted bias | 49.65% | 50.96% | 0.09451 |
| Weak aligned bias | 61.01% | **88.81%** | 0.02957 |
| Full sign alignment | 100% | 100% | 0.00778 |

The weak aligned versus permuted contrast is **+37.85 [33.96, 41.85] percentage points** at the final update, with all 24 seeds favorable. Its increase over the initial contrast is **+26.49 [22.11, 30.80] points**, with 23 of 24 favorable. Averaging the two disconnected worlds within a seed gives exactly 50% fair cross accuracy for every arm. Their observed labels give no information about the missing relative sign between components.

The full chart uses observed comparisons to infer held connected signs before optimization. The weak arm starts well below that ceiling and improves during training. The two weak arms share a nominal bias and final norms. The mean displacement relative to the original norm is 0.4207 for aligned and 0.4450 for permuted on the connected graph. The experiment identifies the effect of the entire initialization rule. An equal-displacement protocol can test the orientation separately. [Exact learning receipts](receipts/learning.safe.json) · [Initialization geometry](receipts/initial-geometry.safe.json) · [Independent count and uncertainty check](receipts/independent-verification.safe.json) · [Replay source](E529_SOURCE.tar.gz)

![The weak aligned curve grows from 61.01 to 88.81 percent. Permuted and random stay near 50 percent. The full chart is at 100 percent and reaches the lowest training objective.](../../../docs/demo/media/rank-one-initialization-geometry.png)
