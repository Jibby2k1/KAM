# Radial loses less ground when context widens

The largest improvement came from restricting attention during training. Both decoders predicted better with a small local window. Radial was less sensitive than dot to the cost of widening that window. These experiments leave open whether either model retrieves useful distant evidence.

![Full training, restricted training and two test-time cuts](split.png)

## Perplexity after 2,048 updates

Lower is better. Each entry exponentiates the mean calibrated loss over 24 fits.

| Attention | Grants dot | Grants radial | Meetings dot | Meetings radial |
|---|---:|---:|---:|---:|
| Full | 147.99 | 146.69 | 163.26 | 158.70 |
| Local retrain | 128.44 | 128.49 | 127.36 | 126.79 |
| Cut at test | 185.96 | 188.16 | 255.69 | 253.04 |
| Cut and recalibrate | 176.32 | 178.65 | 241.17 | 239.38 |

Restricting attention during training improved raw loss, calibrated loss and true-token log rank in every matched cell for each architecture and panel. Cutting attention only at test time hurt. A model that learned with wide attention can depend on earlier inputs even when training from scratch with fewer inputs works better. The contrast cannot separate regularization, optimization and distraction by irrelevant tokens.

## Why the relative result can be misleading

On meetings, widening the window cost dot 248.32 millinats per token and radial 224.45. Subtracting those costs gives radial an extra 23.87 millinats of relative advantage. Both costs are positive. On grants the corresponding costs were 141.73 and 132.47. This is a training and evaluation comparison at one budget on two previously studied panels.

![Adjusted intervals for local gains and changes when attention widens](intervals.png)

| Panel | Local loss saving | Extra saving with full context | Extra log rank saving × 1,000 |
|---|---:|---:|---:|
| Grants | −0.42 [−3.19, 3.14] | 9.26 [1.52, 18.97] | 5.64 [0.49, 10.94] |
| Meetings | 4.46 [0.70, 8.74] | 23.87 [6.11, 42.76] | 16.23 [2.54, 31.75] |

Loss savings are in millinats per token. Both extra savings passed on both panels, with favorable means for all six starts and all four orders. The local comparison passed on meetings alone. Local loss favored radial in 12 of 24 grant pairs and 22 of 24 meeting pairs. The joint local test is unresolved.

## With counts and a full dot anchor

Changing only the candidate from full to local improved blend perplexity on grants from 98.60 to 96.74 for dot and 98.48 to 96.68 for radial. On meetings the corresponding changes were 94.18 to 91.61 and 93.84 to 91.50. The local radial contribution over local dot averaged 0.64 and 1.26 millinats per token. These comparisons are descriptive.

## Verification

Jobs 55535636–55535643 used 4,535 L4 seconds. The 72 full-model control records reproduced byte for byte at the array level. All 48 full blend loss arrays matched within 1e−10. Across the 24 cells, replacing prefixes outside the stated bounds left all tested local suffix logits identical. Each full-model control responded. An independent calculation reproduced every registered interval endpoint. Exhaustive enumeration of 16,170 bootstrap multiplicity patterns preserved every endpoint sign.

## Why the limit is six for most positions

[Explore the reach of each layer](https://www.raulv.dev/KAM/reach-lab.html). The local decoder can attend to the current position and two earlier positions in each of two layers. Stacking these layers gives a five-position window. A Boolean input feature can examine up to four additional predecessors. This gives a uniform upper bound of nine token identities, including the current input.

The flag tests whether a count n is positive and twice n fits inside the current position. At position 8 or later, even the largest possible count, four, passes the second check. Only the first predecessor can determine whether the count is positive. The embedding also mixes at most one preceding token. After allowing four positions for attention, the sharper six-token bound applies at prediction positions 12–149. That covers 138 of the 150 targets in each window.

The [Lean proof](proof/README.md) establishes both bounds for the stated dependency structure. The nine-token limit was registered first. We added the six-token diagnostic before submission. This is a bound on access to token identities for fixed weights, positions and sequence length. It says nothing about facts encoded in those weights. The blended predictor still has access to the full anchor model.

## What each comparison measures

* **Full** uses untruncated causal attention during training and evaluation.
* **Local** trains from the same initialization with both attention layers restricted. It can adapt to that constraint.
* **Cut at test** restricts a full-trained decoder only at evaluation, keeping its original development temperature.
* **Cut and recalibrate** uses the same truncated logits with a new temperature from development data. Positive rescaling leaves standalone token ranks unchanged.

The tests use standalone models trained with ordinary next-token loss. A separate descriptive comparison keeps the [two-token count model and full dot anchor](../increment/README.md) fixed, with the same development weight for both candidates. Only the candidate changes. The full anchor can compensate for a local candidate.

Let G be dot cost minus radial cost. A positive G favors radial. We test G for local models, then the difference G(full) − G(local). A positive difference means that access to more context increases radial’s advantage. The same difference can be written as the cost of restriction for radial minus the cost of restriction for dot. Both models can benefit from longer context even when this difference is small.

## Design and uncertainty

The [preregistered test](PLAN.md) reuses the [six initializations and four batch orders](../training-order/README.md) on fixed panels. The [1,024 objectives](../grant-objectives/README.md) come from [European Commission CORDIS](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip). The [533 transcripts](../teacher-removal/README.md) come from [MeetingBank](https://doi.org/10.5281/zenodo.7983743). We give each grant equal weight and each city half the meeting weight. Each fit trains for 2,048 updates of 4,800 target tokens.

The eight intervals use 200,000 paired bootstrap draws over starts and orders with two-sided Bonferroni adjustment at family level 95%. We also enumerate all multiplicity patterns of these draws. For each contrast separately, a win requires positive lower bounds on both metrics on both panels, plus favorable means for every order and at least five common starts. Reverse the signs for a loss. Other cases remain unresolved. These are previously evaluated texts. Neither a null interaction nor a local win rules out long-range contributions. Predictive sensitivity alone cannot identify use of relevant evidence.

[Standalone tests](tests.csv) · [Scores](scores.csv) · [Paired cells](cells.csv) · [Context costs](costs.csv) · [Gaps](gaps.csv) · [Blends](blend.csv) · [Exhaustive intervals](exact.csv) · [Checks](audit.log)

Only aggregate results are public. Full replay requires the private input windows and archived control fits.
