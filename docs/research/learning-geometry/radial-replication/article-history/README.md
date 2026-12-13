# How far should one article move the forecast?

The current article pointed in a useful direction in all 20 model and source comparisons. Using the article’s own estimate alone lost to pooling in all 20. A fixed quarter-step beat pooling in nine comparisons and beat a constant calibrated on earlier articles in only two. The best step on each measured loss curve lies strictly between the endpoints. Its value on new data is unknown. We tested 499,200 target positions on previously scored sources in simulated reading order.

![First-order opportunity and realized savings](direction.png)

## A useful direction can still be a poor prediction

Each of the 20 measured curves starts at zero saving over the pool. Every curve has a positive initial slope and negative saving at the far endpoint. Both signs held for each of the nine starts in every comparison and survived removing any one episode from the paired mean. The adjusted intervals excluded zero. The curves are continuous, so the largest saving must occur strictly inside the interval. The [interior result](Interior.lean) states the mathematical implication under its hypotheses. The [proof audit](interior.log) covers those hypotheses, not the floating-point model outputs.

There is also a concrete, **post hoc** scale check. For 0 ≤ a ≤ 1/2, mean savings lie between a times the mean of r minus 2a² times the mean of r², and a times the mean of r. Applying the existing [finite inequality](../count-blend/Blend.lean) to the archived numerical moments gives a positive lower bound at a = 1/40 in all 20 cases. Across cases, the smallest lower bound and largest upper bound are 0.022 and 0.210 millinats per target, respectively, rounded. This is a tiny effect. We chose the witness after seeing the moments. It is neither a measured held score for that weight nor a selection rule. [Bound calculations](witness.csv) use exact fractions of the stored rounded episode moments.

For full dot attention on C4, the quarter-step’s linear estimate was 2.093 millinats per target. Curvature consumed 0.721 and the measured saving was 1.371 [0.784, 2.069]. The same step on reviews with local dot attention had a positive linear estimate of 0.437, but cost 0.511 in curvature. Net saving was −0.074 [−0.422, 0.275]. The latter result is unresolved.

## Which comparison matters for prediction?

The quarter-step beat moving toward a mismatched calibration article in 18 of 20 tests. Against the better practical reference of fitting a single share on the 32 available articles, it won only twice, both times on C4 with local attention. The three-period schedule also remained valuable on Reuters. With full dot attention it saved 11.37 millinats over the fitted constant and 11.33 over the quarter-step. No model cleared all 35 required comparisons. We cannot infer an improvement in ordinary pretraining or a radial attention advantage from this result.

## Decisions

| Positive direction | Wins | Losses | Unresolved |
|---|---:|---:|---:|
| Initial slope above zero | 20 | 0 | 0 |
| Pool over equal | 10 | 0 | 10 |
| Pool over own | 20 | 0 | 0 |
| Thirds over constant | 4 | 1 | 15 |
| Partial over pool | 9 | 0 | 11 |
| Partial over own | 20 | 0 | 0 |
| Partial over sham | 18 | 0 | 2 |
| Partial over equal | 17 | 0 | 3 |
| Partial over constant | 2 | 0 | 18 |
| Partial over thirds | 3 | 5 | 12 |
| Partial over dev | 14 | 0 | 6 |

## Perplexity on evaluation articles

Lower is better. Values exponentiate the paired mean token losses.

| Source | Model | Window | Pool | Own | Partial | Sham | Half | Constant | Thirds | Dev |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wire | dot | full | 97.16 | 97.65 | 97.10 | 97.22 | 97.18 | 97.10 | 96.00 | 101.03 |
| reviews | dot | full | 120.09 | 120.82 | 120.06 | 120.14 | 121.87 | 120.01 | 119.99 | 120.01 |
| xsum | dot | full | 98.80 | 99.23 | 98.71 | 98.87 | 100.33 | 98.69 | 98.68 | 98.68 |
| arxiv | dot | full | 106.96 | 107.59 | 106.92 | 107.00 | 107.09 | 106.99 | 106.98 | 108.14 |
| c4 | dot | full | 153.43 | 153.98 | 153.22 | 153.53 | 154.15 | 153.28 | 153.37 | 154.35 |
| wire | dot | local | 97.66 | 98.18 | 97.63 | 97.71 | 97.85 | 97.58 | 97.41 | 100.69 |
| reviews | dot | local | 115.77 | 116.56 | 115.78 | 115.80 | 116.02 | 115.73 | 115.77 | 116.12 |
| xsum | dot | local | 96.59 | 97.13 | 96.55 | 96.66 | 97.18 | 96.53 | 96.56 | 96.60 |
| arxiv | dot | local | 108.47 | 109.13 | 108.44 | 108.51 | 108.63 | 108.49 | 108.49 | 108.95 |
| c4 | dot | local | 150.91 | 151.68 | 150.79 | 151.00 | 151.12 | 151.05 | 150.99 | 151.71 |
| wire | radial | full | 96.69 | 97.17 | 96.63 | 96.75 | 96.71 | 96.67 | 95.61 | 100.31 |
| reviews | radial | full | 119.35 | 120.08 | 119.33 | 119.41 | 120.86 | 119.32 | 119.24 | 119.28 |
| xsum | radial | full | 98.14 | 98.59 | 98.06 | 98.21 | 99.43 | 98.08 | 98.01 | 98.04 |
| arxiv | radial | full | 107.01 | 107.63 | 106.96 | 107.05 | 107.16 | 107.02 | 107.02 | 107.98 |
| c4 | radial | full | 152.89 | 153.47 | 152.69 | 152.99 | 153.50 | 152.75 | 152.83 | 153.72 |
| wire | radial | local | 97.77 | 98.30 | 97.73 | 97.82 | 97.92 | 97.70 | 97.55 | 100.57 |
| reviews | radial | local | 115.60 | 116.40 | 115.61 | 115.64 | 115.84 | 115.57 | 115.59 | 115.91 |
| xsum | radial | local | 96.33 | 96.87 | 96.29 | 96.39 | 96.89 | 96.26 | 96.30 | 96.34 |
| arxiv | radial | local | 107.68 | 108.35 | 107.66 | 107.72 | 107.77 | 107.71 | 107.72 | 108.20 |
| c4 | radial | local | 150.61 | 151.39 | 150.49 | 150.69 | 150.81 | 150.74 | 150.69 | 151.34 |

## What is available at each step?

Each simulated stream has 64 documents from the same source, randomly ordered before scoring. Read 32 documents completely, then freeze their calibration results. Predict 32 different documents, starting each with no personal history. Never feed an evaluation article back into calibration. This is a simulation of sequential access. No claim about real publication order follows.

The **pool** is the mean of the 32 calibration articles’ decoder shares at each position. The **own** share is a Bayesian average over eleven weights from zero to one in steps of 0.1. It starts at 50% and updates from prediction likelihoods of earlier tokens in that article alone. Pooling averages those same causal trajectories from the completed articles. Neither rule changes neural parameters.

The **partial** rule uses 75% of the pooled share and 25% of the current article’s share. The **sham** takes the same step toward a single calibration trajectory paired by row, which is also part of the pool. We separately fit a constant grid share on all 32 calibration documents and three grid shares for consecutive thirds of 50 targets. Additional controls are an equal blend and a continuous constant fitted on 1,024 disjoint development documents. All predictors use the same stronger count smoothing and frozen decoder within each comparison.

## The geometry of the update

Let p be the pooled probability for the observed target, q its probability using only the article’s own trajectory, and r = q/p − 1. Moving a fraction a of the way from pool to own gives

    saving = log((1−a)p + aq) − log p = log(1 + ar)
    initial slope = r
    curvature = −r²/(1+ar)²

A negative average slope rules out any positive average saving along this line on that sample. A positive slope means a small enough move helps. The fixed step of one quarter can still be too large. Its exact cost relative to the linear estimate is r/4 − log(1 + r/4). The [existing Lean proof](../count-blend/Blend.lean) establishes the finite mixture identity and directional criterion. The slope uses the true next token and is a diagnostic. The fixed step uses no target information.

## Design and limits

These panels were already inspected in earlier studies. Reuters and movie reviews each use 16 episodes and 76,800 scored targets. XSum, arXiv and C4 each use 24 episodes and 115,200 scored targets. Only the second half of each episode is scored, totaling 499,200 target positions. Absolute losses are not directly comparable with earlier panels covering all articles.

Full and local attention each use two 192-wide blocks with either dot or radial scores. Local retraining restricts each block to three positions. Input mixing and stacking extend the effective span. Each rule is compared within an identical decoder. Intervals use 200,000 paired crossed bootstrap draws over nine starts and intact episodes, with two-sided Bonferroni adjustment over 220 tests. A win requires a positive lower limit and at least eight favorable starts. Reverse wins are shown descriptively. The intervals condition on the chosen order and development set. Source relationships across episodes may remain.

[Protocol](PLAN.md) · [Scores](scores.csv) · [All tests and episode influence](tests.csv) · [Audit](independent.log). Reproduction requires the private article inputs and preceding study’s receipts.
