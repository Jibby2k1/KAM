# A shuffle leaves a stronger trace when it comes first

We shuffled the same 128 intact batches two ways. In one pair of runs, the network saw them first. In another, it had already trained on 512 other batches. We then gave each pair the same 384 follow-up batches at a constant learning rate.

![The earlier shuffle leaves a larger change in head roles after 384 updates](age.png)

The plotted quantity is how much the shuffle changes **which heads predictions depend on**. For each report we blocked older context in one head at a time. We compared the resulting loss penalties between the two orders, subtracting the average change across heads. A change shared by all three heads therefore disappears. Separate attention measurements used eight fixed development windows.

| Layer two, RMS change in suppression cost, millinats per token | At initialization | After 512 prior updates |
|---|---:|---:|
| Dot immediately after the shuffle | 6.79 | 8.75 |
| Dot after the common follow-up | 23.54 | 1.78 |
| Radial immediately after the shuffle | 7.98 | 9.92 |
| Radial after the common follow-up | 20.11 | 1.95 |

The primary test passed. After the common follow-up the earlier shuffle had a larger effect for both measurements and both scorers in every one of 12 starts. Differences in mean squared loss sensitivity in squared nats were 0.000551 [0.000213, 0.001079] for dot and 0.000401 [0.000178, 0.000719] for radial. The immediate joint test was unresolved. The graph suggests amplification and attenuation over time. The prespecified tests compare arms separately at each horizon.

The difference cannot be explained by a longer shuffled block or a different number of recovery batches. Prior examples, model weights, Adam state and step counter still vary together. This experiment leaves the mechanism open. Clean final loss averaged 5.00988 for dot and 5.00076 for radial at 1,024 updates. Sensitivity says nothing about which order predicts better.

## Verification

All 48 jobs completed in 3,413 summed L4 seconds. The replay checked 96 fits and 576 checkpoints. A [documented correction](REPLAY.md) fixed a cross-architecture initialization assertion before producing estimates. An independent reconstruction using pairwise distances verified the per-report values and all 16 adjusted interval endpoints. The paired bootstrap used 50,000 draws over 12 starts and 1,024 previously studied PNNL reports. These results concern the tested schedule and corpus.

[Study design](PLAN.md) · [Decision rules](STATS.md) · [All eight contrasts](tests.csv) · [Audit](independent.log)
