# A wider shared byte code helped both queries at the same parameter budget

The [later factorial study](../width/README.md) varied sharing and width independently. Widening helped on WikiText. Sharing at fixed width showed no reliable gain.

**Shared dot gave the lowest mean loss on both panels.** Sharing improved final prediction in all four seeds for both queries on both panels. Whether sharing specifically helps the nonlinear KAM query relative to dot remains inconclusive. Neither design established a KAM advantage.

## What the same budget bought

All 16 fits had 29,132 learned weights. Of those, 5,760 paid for one shared 18-dimensional byte code or two separate 10-dimensional codes and the input and output projections. All fits learned from scratch. The first-batch logits and initial held group losses matched exactly across embedding choices for each query and seed. The four seeds saw the same training orders as in the earlier whitening study.

| At 4,096 updates | Wiki bits/byte | Wiki byte perplexity | CRS bits/byte | CRS byte perplexity |
|---|---:|---:|---:|---:|
| Shared dot | 2.8597 | 7.26 | 3.9752 | 15.73 |
| Shared KAM query | 2.8784 | 7.35 | 4.0525 | 16.59 |
| Separate dot | 2.9345 | 7.64 | 4.1614 | 17.89 |
| Separate KAM query | 2.9677 | 7.82 | 4.1832 | 18.17 |

Lower is better. On WikiText, sharing saved 0.07474 bits/byte for dot [0.05367, 0.09622] and 0.08927 for KAM [0.04633, 0.13722]. On CRS, sharing saved 0.18615 for dot and 0.13065 for KAM. These are benefits of the wider shared design at equal cost. The design cannot separate the effect of sharing from that of width.

## Did the relative query result change?

Gain is dot loss minus nonlinear loss in bits per byte. Positive interaction means separation improved the nonlinear query's standing relative to dot. The intervals resample complete seeds and documents together.

| Panel | Updates | Shared gain | Separate gain | Interaction and 95% interval |
|---|---:|---:|---:|---:|
| WikiText | 2,048 | −0.03064 | −0.04058 | −0.00994 [−0.02858, +0.01026] |
| WikiText | 4,096 | −0.01868 | −0.03321 | −0.01453 [−0.04884, +0.01950] |
| CRS | 2,048 | −0.05049 | −0.05663 | −0.00614 [−0.05713, +0.05689] |
| CRS | 4,096 | −0.07727 | −0.02176 | +0.05550 [−0.02036, +0.12175] |

![Query effects and paired intervals](gains.png)

The final WikiText interaction split two seeds in each direction. A paired seed-only t interval was wider [−0.07852, +0.04946]. The CRS estimate changed sign in the longer run. Every interaction interval extends beyond both ±0.005 decision thresholds. These data support neither practical equivalence nor a reliable change. Stop after the planned longer run.

## The extra directions were used

![Likelihood, perplexity, joint dimensionality and interactions](curves.png)

Both designs began with ten joint dimensions. All shared fits reached joint rank 18 and all separate fits reached 20. Despite its lower joint rank, the shared design placed about 13% of normalized table energy beyond the first ten singular directions, compared with about 5.4% for separate codes. This is a descriptive observation. The comparison does not establish which directions caused the gain.

The previous full-table dot decoder scored 2.8323 bits per byte on WikiText with 39,756 parameters. A validation-selected order-five count model achieved 1.9595 on the same full tape at a different compute and storage budget. The shared bottleneck is the better of the two tested allocations. A broader pretraining claim would require a reproducible query gain against matched dot on fresh text with competitive baselines. Both panels here were previously opened.

[Method and decision rule](METHOD.md) · [Aggregate results and seed-level checks](scores.json)
