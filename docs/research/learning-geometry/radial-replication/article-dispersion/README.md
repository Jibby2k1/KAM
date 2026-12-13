# Does an article beat the average of its peers?

An article’s own history beat a single borrowed history in the previous experiment. Averaging the weights from 31 other articles beat the article’s own weight in all 20 whole-window comparisons. On Reuters, fitting separate weights for the beginning, middle and end improved predictions for all four decoder variants. No other source passed that position test. These comparisons use previously scored articles and diagnostic information from other documents. No adaptive rule qualified for fresh evaluation.

![Three effects evaluated across five sources](dispersion.png)

## What changed our interpretation

The earlier control borrowed one article’s trajectory. The new control holds the recipient’s predictions fixed and averages over all 31 alternatives. Across the 20 combinations of source, scoring rule and window, own history still had lower mean loss than a uniformly random alternative. But the penalty for using a random weight exceeded that saving in every combination. Own history lost to the mean weight in all 20 adjusted comparisons. Matching can contain signal even when relying on a single trajectory is too costly.

On Reuters with full dot attention, averaging donors saved 9.19 millinats per token over a random donor [8.26, 10.15]. The article’s own trajectory saved only 4.00 over a random donor. It therefore cost 5.19 relative to the mean [3.85, 6.41]. The own and mean rules have identical average weights over each block at each position. How those weights vary across articles matters.

## What happened on Reuters?

For full dot attention, fitting one share on the other articles gave the decoder an average of 54.3% of the vote. Fitting each third separately gave it 70.4%, 41.5% and 44.8%. This saved 11.48 millinats per target [8.20, 14.45]. The ordinary article posterior instead averaged 71.2%, 62.8% and 56.2%. Its share stayed high through the middle when the comparison favored a much lower share. Full radial showed a similar saving of 11.51 [7.86, 14.92]. The two local effects were smaller at 1.97 and 1.76. All four passed on Reuters. None passed on the other four panels.

The diagnostic uses outcomes on other articles from the same source. It cannot prove that every article has a changing optimum or that the learned decoder internally recognizes position in this way.

## Did forgetting help?

Mixing 2% uniform mass back into the posterior at each step beat retaining only the last 16 observations in all 20 whole-window tests. Against the original cumulative posterior it won three, lost twelve and was unresolved in five. On Reuters with full dot attention this update saved 11.62 millinats per target over the original rule and 6.71 over an equal blend. None of the four model and window combinations cleared all 25 whole-window comparisons. We retain the fixed baselines. The experiment provides no evidence of general radial superiority.

## Whole-window decisions

| Loss A minus loss B | Wins for B | Losses for B | Unresolved |
|---|---:|---:|---:|
| Random − mean | 20 | 0 | 0 |
| Mean − own | 0 | 20 | 0 |
| Half − mean | 15 | 0 | 5 |
| Pooled donor fit − three donor fits | 4 | 0 | 16 |
| Half − own | 4 | 12 | 4 |
| Own − fixed-share | 3 | 12 | 5 |
| Half − fixed-share | 6 | 9 | 5 |
| Refitted constant − fixed-share | 4 | 8 | 8 |
| Development thirds − fixed-share | 6 | 11 | 3 |
| Rolling − fixed-share | 20 | 0 | 0 |

## Perplexity by source

Lower is better. The values exponentiate mean token loss over nine paired fits.

| Source | Model | Window | Half | Own | Fixed-share | Rolling | Dev constant | Dev thirds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| wire | dot | full | 95.82 | 96.29 | 95.17 | 95.76 | 99.57 | 102.32 |
| reviews | dot | full | 121.67 | 120.47 | 120.76 | 121.58 | 119.62 | 119.90 |
| xsum | dot | full | 99.42 | 98.28 | 98.39 | 99.10 | 97.75 | 97.89 |
| arxiv | dot | full | 109.14 | 109.64 | 109.71 | 110.57 | 110.20 | 110.75 |
| c4 | dot | full | 155.26 | 155.07 | 155.23 | 156.54 | 155.42 | 156.05 |
| wire | dot | local | 96.56 | 96.91 | 96.78 | 97.42 | 99.33 | 99.52 |
| reviews | dot | local | 115.64 | 116.13 | 116.31 | 117.21 | 115.63 | 115.50 |
| xsum | dot | local | 96.21 | 96.15 | 96.25 | 97.00 | 95.64 | 95.64 |
| arxiv | dot | local | 110.70 | 111.20 | 111.27 | 112.09 | 111.04 | 110.91 |
| c4 | dot | local | 152.25 | 152.78 | 153.00 | 154.30 | 152.79 | 152.53 |
| wire | radial | full | 95.39 | 95.85 | 94.81 | 95.41 | 98.89 | 100.51 |
| reviews | radial | full | 120.63 | 119.72 | 119.97 | 120.81 | 118.88 | 119.05 |
| xsum | radial | full | 98.52 | 97.65 | 97.74 | 98.47 | 97.11 | 97.19 |
| arxiv | radial | full | 109.19 | 109.67 | 109.74 | 110.60 | 110.03 | 110.23 |
| c4 | radial | full | 154.66 | 154.58 | 154.74 | 156.03 | 154.82 | 155.05 |
| wire | radial | local | 96.63 | 97.01 | 96.91 | 97.59 | 99.20 | 99.50 |
| reviews | radial | local | 115.47 | 115.96 | 116.16 | 117.06 | 115.43 | 115.34 |
| xsum | radial | local | 95.92 | 95.90 | 95.99 | 96.75 | 95.38 | 95.40 |
| arxiv | radial | local | 109.82 | 110.38 | 110.46 | 111.28 | 110.27 | 110.16 |
| c4 | radial | local | 151.91 | 152.46 | 152.68 | 154.00 | 152.41 | 152.23 |

## Why a random comparison can flatter the model

At a given position, keep the recipient article’s count and decoder probabilities fixed. A donor contributes only its weight. Write pᵢ for the probability assigned to the observed token using donor i’s weight. Averaging weights gives exactly the mean probability m because the blend is linear in its weight.

With two donors giving 20% and 80%, the average loss of a random choice is −½ log(0.2 × 0.8) = 0.916 nats. Predicting the mean gives −log(0.5) = 0.693. The 0.223 difference arises even without knowing which article we are reading.

For K donors, let U be uniform and let Q assign probability pᵢ/(K m) to donor i. The expected loss of a random donor minus the loss at the mean is

    average[−log pᵢ] + log m = average[log(m/pᵢ)] = KL(U || Q) ≥ 0.

Consequently the apparent saving from matching an article to its own weight has two components.

    random loss − own loss
      = (random loss − mean loss) + (mean loss − own loss)
      = dispersion penalty        + signed matching benefit

The first term measures the cost of randomizing weights. Only the second asks whether the article’s own trajectory beats the smoother comparison. A single randomly chosen donor need not incur a positive penalty. The [Lean proof](Dispersion.lean) and [audit](dispersion.log) verify the exact expectation identity for positive target probabilities. They cannot determine the second term’s sign.

## What can be used during prediction?

Each 150-target window begins with eleven candidate decoder shares from 0 to 1 in steps of 0.1. The ordinary rule starts uniform and updates candidate probabilities using each observed target’s likelihood. The fixed-share rule keeps 98% of this updated distribution and mixes in 2% uniform probability before the next target. The rolling rule uses at most sixteen previous targets. All reset at each article. Other available references are a 50/50 blend, a constant share fitted on development data and a three-period schedule fitted on the same 1,024 development documents. The schedule chooses the best grid weight in each 50-target third.

For diagnosis we enumerate all 31 other articles in the same source block, keeping position fixed. A separate comparison uses the complete outcomes of those 31 articles to select either one share for the window or a share per third. It measures whether a position pattern transfers across articles within an opened source. It cannot establish that changing the weight inside any individual article is optimal. Donor-based estimates use data unavailable for an isolated new article.

## Data and uncertainty

Reuters and movie reviews each contribute 1,024 articles. XSum, arXiv and C4 each contribute 1,536. These five panels were previously inspected. The stronger count table uses double the usual distinct-continuation escape mass. Each decoder has two attention layers. The local variant was retrained with attention restricted to the current and two previous positions in each layer. The full variant can reach all preceding positions in the window. Both include local input mixing. The dot score uses scaled inner products. Radial adds a key norm penalty.

Each comparison pairs nine starts and resamples intact blocks of 32 articles, retaining all donor relationships within a draw. The [protocol](PLAN.md) specifies 200,000 crossed draws and Bonferroni-adjusted two-sided percentile limits across 800 contrasts. Each tail uses about six extreme draws, so near-zero endpoints are sensitive to simulation error. A win requires the lower bound above zero and eight favorable starts. Descriptive losses apply the reverse rule. Comparisons share data. No inference of radial superiority or fresh transfer follows.

[Mean losses and weights](scores.csv) · [All contrasts](tests.csv) · [Audit](independent.log). Positive savings favor the second method in a comparison of loss A minus loss B. The scripts require the original private arrays and archived receipts.
