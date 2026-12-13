# Optimizer memory changes the cost of continuing weighted training

At update 32 we independently chose where to take the parameters, running gradient mean and running squared-gradient mean from. Each could come from ordinary training or training weighted by the model’s share of the correct token probability in a mixture with counts. We then continued with either objective until update 128. This gives 16 combinations for each scorer, start and order.

The quantity below is the **change in the penalty for continuing with weighting instead of ordinary training**. For each state we subtract ordinary continuation cost from weighted continuation cost. We then compare those differences across inherited states, giving each parameter source equal weight. Positive means a larger penalty.

| Scorer | Both moments, calibrated loss in millinats per target | Both moments, log rank | Mean contribution minus squared-gradient contribution, loss | Same comparison, log rank |
|---|---:|---:|---:|---:|
| Dot | 72.65 [36.73, 99.14] | .07585 [.03702, .10558] | −78.16 [−154.81, −2.67] | .14396 [.07293, .22309] |
| Radial | 70.90 [41.76, 94.40] | .07545 [.04311, .10271] | −79.89 [−168.83, 8.58] | .14986 [.07716, .23982] |

The joint penalty passed for both scorers. The first moment mattered more for rank on average, while the loss estimates pointed toward the second moment with uncertainty for radial. Neither met the prespecified requirement to dominate on both metrics. Moving from ordinary to weighted parameters reduced the first-minus-second contrast by 262.72 and 268.48 millinats respectively, and by .08957 and .07996 in log rank. Both changes passed across scorers. Parameter history matters when interpreting a moment swap.

## Scope and verification

Six starts crossed with four orders on 1,024 previously examined RFC abstracts with 150 targets each. The 95% family intervals use 50,000 paired crossed bootstrap draws over starts, orders and documents with Bonferroni correction across 144 estimates. Hybrid states may be unusual. These interactions cannot establish a better optimizer or a lasting improvement in ordinary training.

All 24 L4 jobs completed in 2,765 summed GPU seconds. Independent checks matched 384 parent controls and 768 endpoints and reconstructed all interval endpoints within 1.2e−14. See [analysis design](STATS.md), [estimates](tests.csv) and [audit](independent-audit.log).
