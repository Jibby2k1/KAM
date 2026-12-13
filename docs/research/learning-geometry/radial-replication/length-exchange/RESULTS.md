# Most of the early gain traveled with update length

![Paired savings after exchanging Adam step lengths](length.png)

We ran ordinary AdamW beside a copy whose two gradient averages were rescaled after update 32. At each update from 33 to 128, a third model took the length of the rescaled model’s adaptive update but kept its own direction. A fourth started with the rescaled averages but took ordinary lengths. Weight decay stayed separate. Each model computed its own next gradient. This isolates global adaptive length while allowing feedback through the new trajectory.

| Perplexity on RFCs at step 128 | Ordinary | Rescale both | Borrow length only | Rescaled history with ordinary length |
|---|---:|---:|---:|---:|
| Dot | 373.96 | 358.04 | 359.28 | 374.41 |
| Radial | 375.24 | 359.58 | 360.87 | 375.29 |

Borrowing only the lengths saved 40.05 and 39.04 millinats per target, compared with 43.49 and 42.62 for the full intervention. The ratios of observed savings are 92.1% and 91.6%. Neither ratio is an equivalence test or a causal fraction.

The direct contrast favored borrowed lengths over rescaled history with ordinary lengths by 41.27 [33.57, 49.93] millinats for dot and 39.18 [28.40, 48.90] for radial. Both simple length effects cleared the joint loss and rank test. The additional history effect at fixed length remained unresolved. The interaction cleared for dot only. There is no shared interaction finding.

This is a coupled experiment on previously studied reports, with six starts, four orders and 1,024 RFCs. The 50,000 paired bootstrap draws adjust across 54 comparisons. All 96 native trajectories replayed exactly. Across 24 jobs, the maximum relative length error was below 0.000004. We have not established a standalone training rule, a full-budget improvement or a benefit unique to radial scoring.

[Absolute scores](scores.csv) · [Paired effects](tests.csv) · [Independent verification](independent.log) · [Statistics](STATS.md)
