# The table evidence drives the WikiSQL band effect

In the original 48 WikiSQL development families, cutting reads from the first block left strict fact following at **106/144**. Cutting the remaining evidence to the same receiver positions in blocks **9–16** reduced it to **5/144**. The first block contributes attention mass and changes the local attention write under the cut. Non-anchor evidence accounts for the large behavioral effect in this comparison. [Frozen protocol](../../scripts/replay_inputs/oracle_value_path/wikisql_band_source_specificity/PROTOCOL.md) · [Verified aggregate](../../scripts/replay_inputs/oracle_value_path/wikisql_band_source_specificity/source-specificity.safe.json)

![Full Flash keeps its strict fact-swap count after a first-block cut. Cutting non-anchor evidence sharply reduces it. A distance-matched background cut preserves most of the original count.](../demo/media/wikisql-anchor-source-specificity.png)

[Vector figure](../demo/media/wikisql-anchor-source-specificity.pdf) · [Plot source](../../scripts/replay_inputs/oracle_value_path/wikisql_band_source_specificity/plot_specificity.py)

| Comparison | Families | Gold-margin difference, logits | Strict count for the two arms |
| --- | ---: | ---: | ---: |
| Stock minus first-block cut | 48 | −0.042 [−0.084, +0.001] | 106/144 vs. 106/144 |
| Stock minus non-anchor evidence cut | 48 | +1.908 [1.574, 2.244] | 106/144 vs. 5/144 |
| Stock minus combined cut | 48 | +1.864 [1.539, 2.194] | 106/144 vs. 7/144 |
| Stock minus nearest-background cut | 47 | +0.052 [−0.019, 0.138] | 103/141 vs. 93/141 |
| Nearest-background cut minus non-anchor cut | 47 | +1.835 [1.488, 2.188] | 93/141 vs. 5/141 |

A strict fact swap requires correct answers in both factual worlds and both answer orders. The primary nearest-background difference is **+62.41 [49.65, 75.18] percentage points** and the margin difference is positive in all three fits. The paired pointwise 95% intervals use 20,000 whole-family draws across the same fixed fits within each cohort. On all 48 families, the anchor-by-evidence interaction is **+0.0025 [−0.0541, 0.0602] logits**. Its point estimate is near zero.

Each cut zeros selected value vectors for the registered reads and retains the original attention denominator. The median issued pre-output-projection displacement across active mirror-layer writes is **5.03** for the first block, **3.77** for non-anchor evidence and **2.07** for the nearest background. The bigger median first-block displacement coexists with its small behavioral effect. The nearest-background control matches token count and the distance caliper; its per-layer and per-head stock mass can differ. Zero of 47 geometry-qualified families passed the 20% stock-mass tolerance over the frozen background sets. A separate stock-only calculation certified the same 0/47 feasibility result for fractional mixtures of these groups. [Stock matching, distances and convex mixtures](../../scripts/replay_inputs/oracle_value_path/wikisql_band_source_specificity/SOURCE_RESULT.md)

The edited HPG array `54092163` completed all three fits and CPU job `54092164` authenticated the three tapes before grading with the original development orientation. Stock, same-value replay, the historical combined cut, and preserved rows outside the receiver region passed the exact checks. The safe aggregate has SHA-256 `e478e93b3f294fe6f52b8f684a10a7cd894b0e101cafa8f201e6a8a3cfc4bc51`. The independent confirmation used the combined source definition. The separate source-cut result here concerns the original development families. [Independent confirmation](WIKISQL_HELD_LAYER_BAND.md)

The fixed-route donor experiment tests a different contrast by holding recipient Q/K and evidence positions fixed while changing donor V. A checked binary example shows that compatibility gating can reproduce full directional answer switches. Distinguishing access to a donor-specific value from that gate requires a stronger comparison, such as two alternative donors with the same specified gate signal in one recipient. [Frozen donor protocol](../../scripts/replay_inputs/oracle_value_path/wikisql_fixed_route_donor/PROTOCOL.md) · [Lean proof](FixedRouteDonorIdentifiability.lean)
