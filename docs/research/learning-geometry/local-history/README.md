# Radial attention relies more on nearby history in this decoder

Training exposed both models to the same ABAB windows. In a two-layer decoder with three visible keys per layer, radial lowered perplexity on Reuters and BillSum. Replacing all but two recent tokens damaged radial more. We cannot attribute the advantage to the quadratic term. The rotated controls harmed predictions by comparable amounts. All panels had already been opened.

![Dependence and controls](effects.png)

## How far does information travel?

Each layer adds two input positions. At the measured positions, the earliest contributing input embedding is at least 27 positions into a window. There the mask condition position ≥ 2n always holds because n ≤ 4. The mask reduces to an active end token and an inner predecessor. The embedding uses at most that one additional predecessor. Thus six input tokens suffice at these positions. All 16 paired fits had zero loss change there with six retained. Thirteen is a looser guarantee that also covers early mask boundaries. Each suffix uses the same eight next-token targets in each of 256 windows. A donor prefix comes from 16 positions earlier in the same window, so the substitution can create an unnatural boundary.

## What did the controlled tests show?

Values below are millinats per target, with paired seed and document-group percentile intervals adjusted over eight tests. The first row measures extra deterioration for radial. The second measures the average over two separate layer edits. The third subtracts the average damage of opposite rotations with matched centered score norm.

| Contrast | Reuters | BillSum |
|---|---:|---:|
| Retain two, radial cost − dot cost | 19.02 [0.92, 37.37] | 150.67 [103.23, 209.69] |
| Affine replacement − untreated | 39.46 [34.66, 46.71] | 41.87 [36.94, 47.76] |
| Affine replacement − rotated controls | −0.80 [−5.77, 6.88] | 5.19 [−1.57, 11.26] |
| Native dot − radial | 4.75 [1.55, 8.00] | 10.75 [5.64, 16.53] |

The two control-adjusted intervals include zero. Evidence for unique benefit of the quadratic term fails the prespecified rule. The first, second and fourth rows passed on both sources. Results condition on these panels, seeds and training protocol.

## Is the source reversal just frequency?

| Source | Dot PPL | Radial PPL | Two-token Witten–Bell PPL |
|---|---:|---:|---:|
| Reuters | 24.05 | 23.93 | 32.63 |
| BillSum | 22.89 | 22.65 | 30.04 |
| Books | 714.11 | 718.91 | 2230.44 |
| Abstracts | 182.95 | 183.32 | 430.14 |

Each model uses 38,400 prediction targets per source per fit. Books and abstracts are descriptive. The sign reversal survives weighting each source to common bigram frequency bins. For Reuters and books the gaps become +5.14 and −6.90 millinats with only 51.0% overlap. Realized target frequency is retrospective. Coarse matching leaves within-bin and content differences.


## Reproduction and uncertainty

ABAB means four passes alternating cohorts. Each pass contains the same 3,072 common windows and 1,024 from one cohort. Every 151-token window provides 150 targets. We trained two layers of width 192 with three heads and 512 AdamW steps of batch size 32. Each primary source has 256 windows. We checked the training streams, parameter and optimizer hashes, losses and predictions against the earlier ABAB runs.

The affine approximation uses each head’s mean key on 64 training windows. For three visible keys the centered score edit lies in a plane. Both rotations turn it 90 degrees in opposite directions within that plane. With two keys the two signs are the available controls. One key cannot change its weight. We restored the original logits after each layer experiment.

We resampled 16 seeds jointly across arms and resampled documents by source group with replacement 100,000 times. Percentile tails were 0.025/8. Decisions also require at least 13 consistent seed signs and the same sign after every group deletion. Sources and data restrictions follow the [training-coverage study](../training-coverage/README.md). Aggregate results only.

[Tests](gates.csv) · [Loss by suffix](widths.csv) · [Scores](native.csv) · [Layer edits](edits.csv) · [Frequency bins](bins.csv) · [Matched bins](common.csv) · [Formal results](geometry.md).

## Does alternating require unequal learning rates?

![Training order and learning rates](rates.png)

Equalizing the middle two passes preserved the effect of alternation. It widened the gap mainly by making grouped training worse. Flattening after warmup worsened absolute perplexity in all four cells. Both interventions preserve the sum of nominal rates. Adaptive optimizer state can still differ. The two new schedules use 16 adjusted tests, two sources, two architectures, two schedules and two contrasts per cell. [Estimates](estimates.csv) · [Perplexity](scores.csv).

## Training for more visible keys

![Learning paths by source](curves.png)

Perplexity on 256 windows of 150 targets per source, pooled over 16 paired seeds. Each cell gives **dot / radial**, lower is better. Models trained separately for 512 steps with the same data, ABAB order, starts, learning rates, parameter count and dense tensor shapes. Width includes the current key. All panels were previously examined.

| Visible keys per layer | Reuters | BillSum | Books | Abstracts |
|---|---:|---:|---:|---:|
| 3 | 24.05 / 23.93 | 22.89 / 22.65 | 714.11 / 718.91 | 182.95 / 183.32 |
| 16 | 24.62 / 24.37 | 21.99 / 21.75 | 701.72 / 702.78 | 178.44 / 178.61 |
| 150 | 24.04 / 23.82 | 23.68 / 23.45 | 764.12 / 753.86 | 175.70 / 175.73 |


Native savings for radial over dot in millinats per target, followed by the change in that advantage from three keys. Intervals adjust for eight estimates with the same decision rule as above.

| Panel | Keys | Saving | Change |
|---|---:|---:|---:|
| Reuters | 16 | 10.01 [6.93, 13.03] | 5.26 [1.12, 9.34] |
| Reuters | 150 | 9.08 [5.86, 12.36] | 4.34 [−0.34, 8.87] |
| BillSum | 16 | 10.89 [4.74, 16.62] | 0.14 [−8.78, 8.14] |
| BillSum | 150 | 9.75 [4.21, 16.80] | −1.00 [−7.90, 6.55] |

All four same-width comparisons pass. Only the Reuters change at 16 passes. Neither width has evidence of an increased radial advantage across both primary sources. The larger relative advantage on Reuters at 16 coexists with worse absolute perplexity for both models. The books ranking reverses at 150, where both models score worse than at 16. Removing 63 bills with overlap concerns preserves the direction of the three BillSum gaps. Restricting the wider models to three visible keys after training damages predictions, which measures dependence under a mask change. It cannot establish whether the model learned to retrieve distant facts.

[Adjusted estimates](field.csv) · [All means and narrowing costs](points.csv) · [Stepwise scores](trajectory.csv). Narrowing costs are changes in nats per target. In the CSV files wire means Reuters, bill means BillSum, articles means abstracts and filtered denotes the 193 retained bills. Count-bin indices 0 through 5 denote 0, 1, 2–7, 8–31, 32–127 and 128 or more training occurrences. No pair occurred exactly once. The Witten–Bell control interpolates continuations with the shorter history using the number of distinct continuations as the backoff weight, ending with add-half target counts over 2,046 tokens.
