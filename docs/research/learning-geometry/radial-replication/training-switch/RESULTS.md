# Does the network recover from early confidence weighting?

Ordinary training after warmup removed most of the observed loss gap. Switching in the other direction was costly even after a good start. Both dot and radial behaved this way.

![Four learning curves and the effect of changing only the first 32 updates](switch.png)

## What changed at update 32?

Ordinary training gives every observed token the usual log-loss gradient. Direct training for a blend multiplies that gradient by p/(p+c), where p is the neural probability of the target and c is the out-of-fold count probability. When the table assigns nine times as much probability to the observed token as the network does, the network gets one tenth of its ordinary gradient. This can make it difficult for the network to learn from its mistakes.

We changed the rule after update 32, preserving optimizer state. Every run saw 4,096 updates. We evaluated the neural predictor alone and a 50/50 blend with the calibrated count table. Each entry is perplexity from the pooled mean log loss. Lower is better.

| First 32 | Next 4,064 | Dot | Radial | Dot blend | Radial blend |
|---|---|---:|---:|---:|---:|
| Ordinary | Ordinary | 156.54 | 156.54 | 123.89 | 123.56 |
| Weighted | Ordinary | 158.98 | 158.41 | 124.31 | 123.83 |
| Ordinary | Weighted | 538.57 | 542.77 | 134.40 | 134.54 |
| Weighted | Weighted | 626.60 | 631.68 | 137.50 | 137.49 |

## The early effect depends on what follows

Compare two runs that differ only in the first 32 updates. Under ordinary continuation the extra standalone loss was 15.47 [2.53, 31.53] millinats per target for dot and 11.82 [−1.29, 25.02] for radial. Dot's loss interval excluded zero, but its log-rank interval included zero. Neither met the joint rule. We did not establish equivalence.

Under weighted continuation, that early change cost 151.40 [124.68, 176.30] and 151.70 [122.43, 183.89] millinats. Subtracting the first contrast from the second gives the interaction. Using unrounded estimates, dot's interaction was 135.93 [109.41, 163.57] and radial's was 139.88 [110.91, 173.72]. Even with the table at evaluation, the interactions were 19.37 [9.73, 28.84] and 19.48 [9.29, 29.54]. All four passed the loss and rank checks. Later weighting hurt with either start.

## Scope and audit

The 1,024 previously examined RFC documents contributed 153,600 targets per fit. We selected the switch after examining earlier trajectories. The two periods differ in duration and learning rate. This result establishes a schedule interaction under these conditions. It does not identify a universal critical period, an advantage specific to radial scoring, or the mechanism responsible for the interaction.

Across six starts and four orders per scorer we trained 96 switched fits and reused the two constant schedules. All switched prefixes matched their original controls. The 24 paired L4 jobs took 7,359 summed GPU seconds. We used 50,000 paired resamples of starts, orders and documents and adjusted the intervals across 60 tests. An independent calculation averaging the arms before subtraction reproduced all 120 interval endpoints within 6 × 10⁻¹⁵ nats or corresponding metric units.

[Protocol](PLAN.md) · [Statistics](STATS.md) · [Metrics](scores.csv) · [Intervals](tests.csv) · [Checkpoints](trace.csv) · [Independent audit](audit.log)
