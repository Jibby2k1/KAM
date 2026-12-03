# A held Llama intervention separates individual row bends from their interaction

The earlier two-group test put both displayed-code rows in the same group and found a large midpoint deficit. A fresh 96-family assessment separates those two rows and keeps the five other menu rows as a third group. A complete 27-arm dose grid on the same frozen block-16 cut, candidate bank and original mask finds **0.785 [0.737, 0.833] logits** of summed within-row bending and **0.443 [0.422, 0.464] logits** of between-row coupling. Both effects are present. Individual bending dominates by the registered criterion.

| Pooled represented component | BF16 point | Paired 95% interval |
| --- | ---: | --- |
| Full donor shift | +7.860 | [7.628, 8.098] |
| Joint midpoint deficit | +1.318 | [1.246, 1.390] |
| Original two-code group bending | +1.228 | [1.162, 1.293] |
| First code row bend | +0.293 | [0.277, 0.310] |
| Second code row bend | +0.491 | [0.455, 0.528] |
| Sum of the two code row bends | +0.785 | [0.737, 0.833] |
| Interaction between code rows | +0.443 | [0.422, 0.464] |
| Remaining five-row group bend | +0.017 | [0.012, 0.022] |
| Outer two-group endpoint coupling | +0.074 | [0.066, 0.081] |

The analysis averages the three fixed doses of the remaining rows with weights \(1/4,1/2,1/4\). The two code row bends and their coupling sum exactly to the original two-code group component for every view and family. The adjusted lower bound for bending minus coupling is positive. The code coupling is positive at all three doses under the adjusted tests. The even and odd moderation terms fail the registered 0.15-logit magnitude criterion. Their small descriptive intervals are retained in the aggregate. [Protocol and scope](PROSPECTIVE_E699.md) · [Thirty adjusted bounds and the primary and FP32 estimates](assessment.safe.json)

All 96 families pass the strict sixteen-view stock gate. Inference uses 65,536 whole-family draws, paired across all arms and stratified over eight source strata. The nominal 95% intervals in the table describe each component. The decision uses the 30 prespecified one-sided bounds. All six BF16 versus promoted-FP32 equivalence checks pass. This is a decomposition of a represented finite intervention and its frozen two-code margin. It leaves path-specific mediation and infinitesimal curvature open.

One Joel RTX PRO 6000 ran commissioning job 53975471 and the held comparison 53976235. Owner-local CPU jobs 53976066 and 53977342 authenticated and graded the scopes. The held GPU took 13 minutes 39 seconds. The original pooled result has SHA-256 2bd9a490a4beb9ecfc884b987dd3df7489c7aebff36e4dfd249e8794d6e78925. The source, labels and per-view scores stayed on HiPerGator.
