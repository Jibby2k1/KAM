# How much room is left for tuning the step?

A small step toward an article’s own forecast pointed in a useful direction in 74 of 80 comparisons. Taking the full step hurt in all 80. Even choosing the best step separately for each group after seeing the answers saved at most 0.00296 nats per target on average across the tested cases, about 0.30% in perplexity. Adjusted intervals placed 79 of 80 cases below the 0.005 threshold. This limit covers these two update directions on previously scored sources, with one step size shared by each group.

![Continuous hindsight gains](ceiling.png)

## Why we stopped tuning a single step size

All 16 combinations of decoder score, window, calibrated baseline and update direction fell below the practical threshold with adjusted evidence on at least one source. No configuration passed both quarter-step comparisons on all five sources. The quarter-step won against the mismatched control in 72 of 80 comparisons but improved on its fitted baseline in only 37. A useful input signal leaves little room for improvement if calibration already captures most of it.

The largest mean hindsight saving was 2.959 millinats per target on Reuters with full radial attention, a constant starting share and the raw update. Its adjusted interval was [1.349, 5.050] millinats, crossing the threshold of 5. The corresponding mean fell to 0.74 when starting with three fitted shares. We cannot conclude that the largest case is below threshold in the population. Nor do the scores establish radial superiority.

Numerically, every gap between the mean saving at the optimizer’s choice and its tangent upper bound was below 3.3 × 10⁻¹³ nats per target. This concerns optimization on the observed sample. The statistical intervals are much wider.

## Decisions across 20 comparisons per row

| Baseline | Direction | Positive slope | Harm at full step | Quarter beats baseline | Quarter beats sham | Below threshold |
|---|---|---:|---:|---:|---:|---:|
| constant | raw | 18 / 20 | 20 / 20 | 12 / 20 | 18 / 20 | 19 / 20 |
| constant | centered | 18 / 20 | 20 / 20 | 7 / 20 | 18 / 20 | 20 / 20 |
| thirds | raw | 20 / 20 | 20 / 20 | 12 / 20 | 18 / 20 | 20 / 20 |
| thirds | centered | 18 / 20 | 20 / 20 | 6 / 20 | 18 / 20 | 20 / 20 |

## Savings in millinats per target

Ranges show the minimum and maximum across 16 configurations on each source. These are ranges of paired means, not uncertainty intervals. Each configuration combines a baseline, direction, attention score and window.

| Source | Fixed quarter | Best continuous fraction per fit | Best continuous fraction per group |
|---|---:|---:|---:|
| wire | 0.052 to 2.466 | 0.283 to 2.830 | 0.410 to 2.959 |
| reviews | -0.181 to 0.360 | 0.057 to 0.391 | 0.126 to 0.498 |
| xsum | 0.261 to 0.817 | 0.304 to 0.824 | 0.397 to 0.979 |
| arxiv | 0.154 to 0.611 | 0.228 to 0.620 | 0.340 to 0.783 |
| c4 | 0.738 to 1.517 | 0.742 to 1.685 | 0.984 to 1.876 |

## What the ceiling covers

We tested one number shared by a group of 32 scored articles for each fit. Each group also has 32 distinct calibration articles from the same source. These are randomized episodes, not a claim about chronological order. The calibration documents determine either one constant decoder share or a separate share for each third of the 150 targets, using a grid from zero to one by tenths. The baseline is frozen before prediction.

The **raw** endpoint uses the current article’s Bayesian share based only on earlier tokens, starting from uniform mass over the eleven shares. The **centered** endpoint adds the difference between that share and the calibration articles’ mean trajectory to the fitted baseline. Clip the endpoint once to [0,1]. The quarter-step moves 25% of the way to the selected endpoint. The sham substitutes the corresponding calibration article’s trajectory. All methods blend the stronger count table with the frozen decoder. See the [preceding experiment](../article-history/README.md) for details of the articles and training.

An oracle sees all answers and chooses the best continuous fraction between zero and one, separately for every episode and seed. This is more freedom than choosing one fraction per source. Its gain bounds what any common step can achieve on these same episodes along the same lines. It does not bound methods that choose a different step for each article or token, change the endpoints, train new representations or use new data.

## A check on the optimizer

Let p and q be the positive probabilities assigned to an observed token by the calibrated baseline and endpoint. Define r = q/p − 1. The average log-loss saving for a step a is

    F(a) = mean log(1 + ar)
    g(a) = mean r/(1 + ar)

Each term is concave. At any trial step b the tangent sits above the curve. A line on [0,1] reaches its maximum at an endpoint, so

    F(b) ≤ maximum saving ≤ F(b) + max(−b g(b), (1−b) g(b)).

We bisected the derivative for 36 rounds and checked the tangent gap at the selected step, including boundary solutions. The [Lean proof](Tangent.lean) verifies the bound and slope for a fixed sample over the reals. Its [axiom audit](tangent.log) used only standard axioms. The reported numerical gap is a floating-point diagnostic. It does not certify all rounding or sampling error.

## Study design

These five panels had been scored before. Reuters and reviews each contribute 16 episodes. XSum, arXiv and C4 each contribute 24. Together the evaluation halves contain 499,200 target positions. We repeated the computation over nine matched starts for each architecture. Dot uses scaled inner products. Radial adds a key norm penalty. Full attention can reach the available prefix, while the local control is retrained with three positions per attention block.

The 400 paired contrasts use 200,000 multinomial bootstrap draws over starts and intact episodes. The intervals use a two-sided Bonferroni adjustment for a nominal 95% family. An effect requires a positive lower limit and eight favorable starts. We fixed the practical threshold of 0.005 nats per target before new scoring. This corresponds to about a 0.5% relative reduction in perplexity. The threshold is a research decision, not a universal measure of value. The test named Veto evaluates this threshold minus the numerical upper bound. Harm is the loss at the full step minus baseline loss. Sham is sham loss minus quarter-step loss. The slope is evaluated at zero and depends on the observed answers.

[Design](PLAN.md) · [Scores](scores.csv) · [Contrasts](tests.csv) · [Independent checks](independent.log). Replaying the scripts requires the private input arrays and preceding receipts.
