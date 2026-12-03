# Sixty new comparisons identify one stored low-rank chart

The previous construction identifies a rank-at-most-six perturbation that preserves all original MASH-QA fit rankings while changing a cross-bank contrast. This replay fixes a 60-dimensional chart with a shared rank-six factor. A single bank reassignment keeps each original query and bank occurrence, and takes both question sides together to a new bank. It gives 23,118 eligible cross-bank score differences. The selector uses only their features and no labels or fitted weights.

| Exact-factor chart measurement | Result |
| --- | ---: |
| Minimum singular gain on the 60 selected cross-bank contrasts | At least 1.741 × 10⁻⁹ |
| Original same-bank map Frobenius upper bound | 5.125 × 10⁻¹⁴ |
| Selected inverse residual Frobenius upper bound | 3.590 × 10⁻⁶ |
| Same-size canonical spread, numerical rank at the shared nominal cutoff | 8 of 60 |
| Same-size canonical spread, certified positive gain | Unresolved |

The outward lower bound stored in the receipt is 1.7416685605317345 × 10⁻⁹. It is more than 33,000 times the original map's certified upper bound and remains small in absolute chart units. With fewer than 60 added scalar observations, the new map has a nonzero kernel within the chart. Along some unit vector in that kernel the augmented observation norm cannot exceed the original upper bound. The 60 rows therefore suffice and are necessary for this particular certified gain on this stored chart. The result covers neither general rank-six score fields nor learning from signs or finite-precision noisy supervision.

The pivoted selection touches 17 distinct reassigned banks and 19 distinct question endpoints. The independent original map comparison covers the same 470 query occurrences and 235 banks as the earlier geometry result. Numerical rank descriptors share one nominal cutoff. The positive certificate instead uses outward bounds on exact products of stored binary64 factors. [Protocol and proof details](PROSPECTIVE_E651.md) · [Generated replay](README.md) · [Preceding rank-six witness](../fit_joint_null_constructive/RESULT.md)

HiPerGator job **53956373** completed in 28 seconds on two UF-DSI CPU threads. The output is the complete geometry summary. [Assessment receipt](receipts/assessment.safe.json)
