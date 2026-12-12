# Forecasts improved, but query neighborhoods failed the matched test

[Interactive trajectory](trajectory.html) · [Methods](METHODS.md) · [All 36 checkpoints](scores.json) · [Secondary checks](stress.json)

**Decision — stop the predictive-neighborhood claim.** On previously opened APNIC prefixes, training a standalone dot-product copy head increased next-token agreement among close queries. All nine increases fell below their matched permutation thresholds. A change of coordinates that preserves the forecast almost erased the longest measured loop in every primary fit. These results give no reason to interpret that loop as a learned forecasting mechanism.

## Registered diagnostic

We fit on opened CERN and Cleveland short tapes and evaluated 68,510 APNIC targets. The same 581 anchors span 44 dates. A neighbor must come from a different date and have a different final query token. The null shuffles next-token labels within final-token groups, preserving frequency differences as the neighbors change. In every primary fit, agreement gain had to exceed its permutation 95th percentile and the query disruption penalty had to have a positive lower 95% date bound.

| Width 32 seed | Five-neighbor gain, pp | Null 95th, pp | Upper tail | Swap penalty, nats [date interval] | Final full NLL |
|---|---:|---:|---:|---:|---:|
| 71 | 3.55 | 8.16 | .888 | .0408 [.0042, .0768] | 5.0190 |
| 72 | 4.51 | 9.19 | .898 | .0352 [−.0062, .0750] | 5.0155 |
| 73 | 6.54 | 6.99 | .131 | .0488 [.0082, .0913] | 5.0233 |

Swapping the older query lookup changed 498 anchors. The average penalty was positive in each fit, with one interval crossing zero. Across 100 donor maps the median penalties were .0296, .0272 and .0249 nats. Some assignments helped. Evidence of input use cannot by itself explain the learned metric.

All nine final full-panel losses (5.015–5.024 nats) beat uniform attention (5.261), one- and two-token suffix backoff (5.151 and 5.158) and the fit unigram (5.073). At width 32 the second epoch was better than the third on this panel. We retained the registered third epoch. **On the anchors alone the unigram won**, 6.068 versus 6.154–6.170 for the primary fits. Restricting to common predecessor tokens changes the target mix. Only 184 anchors could receive any copy probability. This evidence concerns an opened diagnostic, with no comparison to a pretrained decoder or a KAM arm.

## What survives a change of coordinates?

The following secondary stress test rescales one query direction by 20 and inversely rescales keys. Its algebra preserves all attention scores, with maximum measured discrepancy 6.42 × 10⁻¹⁴ across 12 primary checkpoints. Each row uses the same 72 sampled anchors before and after the change.

| Seed | Neighbors retained | Longest H₁ before | After | Centered score geometry |
|---|---:|---:|---:|---:|
| 71 | 51.1% | .11565 | 0 | .11125 |
| 72 | 47.5% | .10636 | 0 | .01155 |
| 73 | 64.0% | .11723 | .00141 | .00994 |

The centered score geometry survives reparameterization (maximum unit Gram error below 4 × 10⁻¹³). Its agreement gains also failed the last-token reference, upper tails .885, .614 and .158. Repeating the raw query comparison with one representative per distinct token pair (270 points) or shuffling within date and final ID gave upper tails ≥ .410. These checks followed inspection of seed 71.

The 72-point mean H₀ merge distances were .628–.629 versus Gaussian medians .835–.840. Longest H₁ lifetimes fell below the central Gaussian ranges in all three fits. At 48 points two of three instead lay inside those ranges. A Gaussian draw lacks repeated token pairs and shared lookup entries. Density and discrete composition complicate any interpretation of short bars. These controls provide no evidence for a distinctive long-lived predictive cycle.

The effective rank at width 32 fell from 10.6–17.4 to 4.2–4.6 after one epoch and recovered to 8.8–9.7. Mean final five-neighbor overlap with the other seeds was 34–39%. Five random 12-D projections retained 31–43% on average by seed. The fixed initial two-dimensional PCA view retained only 5–15%. All inference used the full representation. Ten-neighbor agreement also increased descriptively. At widths 16 and 64 even the smallest primary-style permutation upper tail was .126.

## Limits

One reference bank, three initializations per width, one nested topology sample and one benchmark publisher cannot exclude structure elsewhere. Conditioning on the last token need not make labels exchangeable. The bootstrap conditions on the chosen donors and fits. An invertible stretch changes finite distances and persistence without changing the underlying prediction function. It does not rule out useful geometry in a specified metric. A future argument about forecasting should specify the metric and its invariances before interpreting a trajectory.
