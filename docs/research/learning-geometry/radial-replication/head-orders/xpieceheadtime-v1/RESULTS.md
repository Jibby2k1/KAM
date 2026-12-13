# When can we anticipate a head’s later role?

On 1,024 PNNL reports, choosing a second-layer head at update 32 identified a higher final suppression cost for dot alone. Neither scorer showed a clear improvement over selection before training. At 128, a secondary comparison passed for both scorers.

At each checkpoint a fixed development probe identifies the head attending most to tokens beyond the last three positions. At the end of training we remove access to those older keys in each head individually and redistribute attention over recent keys. We subtract the average cost in the other two heads from the selected head's cost. A positive gap means greater sensitivity relative to its neighbors.

| Selection, layer two | Dot | Radial |
|---|---:|---:|
| Update 32 | 54.30 [11.97, 77.46] | 39.22 [−32.85, 97.24] |
| Improvement from initialization to 32 | 59.37 [−22.91, 107.30] | 19.39 [−91.00, 115.16] |
| Update 128 | 58.53 [33.01, 78.11] | 70.01 [23.50, 102.50] |

Values are millinats per target with adjusted bootstrap intervals. The primary test required both rows involving update 32 to pass for both scorers, including rank and consistency checks. It failed. Selecting the same physical head as at the end in 23/24 dot and 16/24 radial fits does not guarantee a better choice than at initialization. [Worked example and proof](proof/README.md)

The opened panel comprises 153,600 targets. We crossed six starts with four training orders for each scorer. Jointly resampled starts, orders and reports in 50,000 draws, correcting for 112 tests. The selection rule used eight development windows. No held costs determined head identity. [Design](PLAN.md) · [Decision rules](STATS.md) · [All results](tests.csv) · [Checks](audit_timing.log)
