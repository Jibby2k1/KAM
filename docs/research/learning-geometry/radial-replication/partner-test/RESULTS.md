# The mathematical inverse helped, but simpler controls did better

Anchored training rewards both the neural prediction and its equal mixture with counts. At an ideal optimum with a fixed count distribution, we can recover the true probabilities. For every token take the neural probability p and count probability c, compute p(p+c)/(2p+c), and normalize over all tokens.

We applied this correction to both ordinary and anchored networks. It requires counts at prediction time. Training used a reference fitted on the other three folds. At evaluation the count model used all training windows. The ideal identity need not hold for this change of reference or for a finite trained model.

## What happened to loss?

Each cell is a saving for the corrected anchored model in millinats per target. Positive favors the correction. The last two columns are the primary controls. Intervals adjust across 144 tests.

| Panel and scorer | Against raw anchored | Against corrected ordinary | Against calibrated ordinary blend |
|---|---:|---:|---:|
| RFC dot | 93.49 | −31.60 [−40.26, −24.00] | −214.12 [−228.65, −197.10] |
| RFC radial | 94.16 | −30.60 [−38.68, −24.41] | −215.01 [−229.71, −198.00] |
| CORDIS dot | 94.43 | −37.01 [−41.21, −33.49] | −223.33 [−235.19, −212.90] |
| CORDIS radial | 95.58 | −38.02 [−41.68, −34.42] | −226.67 [−238.95, −215.64] |

The correction cleared the raw network controls on both loss and rank. It failed the primary test for every scorer and panel. For RFC dot, perplexity improved from 168.51 to 153.47, but ordinary training with the same correction reached 148.69 and the calibrated ordinary blend reached 123.89. Even the uncalibrated ordinary blend reached 127.97. This rules out an explanation based only on calibration in this example.

**Decision.** Retain the equal blend. The raw gain does not demonstrate recovery of the true distribution. Both scoring rules show the same limitation on these previously examined panels.

## Verification

The 24 paired jobs used 7,636 L4 seconds. All 96 trajectories matched. The two panels each contain 1,024 works with 150 targets. Paired draws crossed six starts and four orders with RFC reports or 166 CORDIS funding calls. Independent reconstruction matched all 288 interval endpoints to within 3.5 × 10⁻¹⁵.

[Scores and perplexity](scores.csv) · [All paired estimates](tests.csv) · [Decision rules](STATS.md) · [Replay checks](independent.log)
