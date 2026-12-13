# Which heads use the older part of the prefix?

In the second layer of the recency-biased models, exchanging older values across reports raised loss by 69.18 versus 5.25 millinats per target for the least versus most local dot heads. Radial costs were 78.23 versus 6.21. Removing older keys from all three second-layer heads also hurt both models. The evidence supports different roles for heads in these trained models. It does not establish a radial advantage.

![Exchanging distant values and suppressing distant keys](values.png)

These are plain width-192 models trained with a priority for the latest three positions. Each head received a score for how much attention it paid those positions on eight development windows. Within each fit and layer we selected the heads with the smallest and largest scores before evaluation. “Distant” begins just three positions back. Each report contains 150 next-token predictions. This is a short-context experiment.

## Two interventions answer different questions

1. Keep the query, keys and attention weights of the receiving head. Replace the values at older positions with values from the corresponding positions in another report. Recompute subsequent operations. A cost shows sensitivity to which values are read.
2. In all three heads of a single layer, remove older keys and renormalize over the latest three. A cost shows a benefit of the intact layer relative to this restriction. It does not identify the benefit of any one head.

| Scorer and layer | Exchange in least local | Exchange in most local | All-head restriction |
|---|---:|---:|---:|
| Dot 1 | 0.03 [−0.74, 1.02] | 0.91 [−0.36, 2.48] | 15.88 [12.31, 18.91] |
| Dot 2 | 69.18 [46.74, 91.30] | 5.25 [1.78, 10.03] | 128.85 [107.70, 148.01] |
| Radial 1 | 0.20 [−0.52, 1.70] | 0.15 [−0.69, 2.02] | 23.22 [18.78, 29.12] |
| Radial 2 | 78.23 [52.15, 107.92] | 6.21 [3.28, 9.74] | 139.26 [122.59, 155.31] |

Entries are increases in millinats per target. Paired 95% intervals adjust for 80 tests. Resampling kept the two directions of each of 512 report exchanges together and crossed six starts with four data orders. The same 1,024 PNNL reports informed the hypothesis.

The second-layer exchange cost difference was 63.92 [42.02, 84.57] for dot and 72.02 [47.08, 102.72] for radial. Both also passed the comparison against exchanging recent values in the same heads. This means the difference between heads depended on the region exchanged. We did not establish that the least-local head is more sensitive to older values than recent ones.

First-layer individual exchange effects were uncertain. Restricting the entire layer still hurt. Restriction changes the normalization, head count and the possible routes that remain. Even when the second layer is restricted, its recent inputs may carry information from earlier positions.

## Does attention mass explain this?

Older positions received 59.5% versus 30.6% of weight in the selected second-layer dot heads and 57.1% versus 32.5% for radial. The cost ratio was about 13 in each, larger than the roughly twofold weight ratio. Dividing cost by mass is descriptive. The exchanged values, output projections and downstream sensitivity can all differ. The [formal result](proof/README.md) bounds the displacement of a head by its remote weight times the largest change in a value. A verified example shows why exchange alone cannot establish predictive benefit.

The earlier three-position models trained from scratch still had lower perplexity than these longer-prefix models. An existing model can depend on a route that another model learns to do without.

[Protocol](PLAN.md) · [All tests](tests.csv) · [Decisions](decision.log) · [Attention mass](mass.csv) · [Audit](audit.log)

The 24 jobs used 1,988 L4 seconds. The checks matched all 48 baseline fits and independently reproduced all adjusted bounds. Use `python decision.py` and `MPLBACKEND=Agg python value_plot.py` with the released tables. Raw GPU replay requires the private document arrays.
