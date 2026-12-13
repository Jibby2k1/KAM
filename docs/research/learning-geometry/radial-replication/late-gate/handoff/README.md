# Early access leaves a lasting trace in the weights

**The first 256 updates changed the size of the learned vector through update 2,048. We could not establish a reliable gain in prediction.** All 12 primary comparisons missed the decision rule. In both dot and radial attention, giving the true marker early more than doubled the final mean vector length compared with predicting throughout. The training curves for recognizing the marker almost coincide.

![Nearly identical marker learning curves and diverging vector magnitudes](trajectory.png)

## What we switched

We used the [same late vector](../README.md) after the first decoder block. Every new fit trained a reader and sent an extra gradient into the first block at 10% of the language gradient norm. We changed what multiplied the vector during the first 256 and remaining 1,792 updates.

| Schedule | First | Remaining | Mean length over final 16 pre-update states, dot / radial |
|---|---|---|---:|
| Q | Predicted | Predicted | 0.371 / 0.373 |
| W | True | Predicted | 0.804 / 0.806 |
| H | True | True | 0.817 / 0.818 |
| D | Predicted | True | 0.375 / 0.377 |
| R | Shuffled | Predicted | 0.238 / 0.238 |

Primary evaluation used each new model’s own predicted gate. B is the original decoder without the offset. W saved 0.09–1.77 millinats per target over Q across the four model and source combinations. All four adjusted intervals included zero. W also failed against shuffled starts and B. Disabling W’s vector after training cost 0.75–3.83 millinats compared with 0.31–0.77 for Q. These are descriptive interventions. Dependence on a component after training and gains from training with it answer different questions.

## A clue about supervision

When we kept the marker exact throughout training and evaluation, adding the auxiliary backbone gradient cost 4.14–8.22 millinats relative to L. Only radial XSum excluded zero, with a cost of 7.61 [0.57, 14.51]. The remaining panels allow either sign. The common interference hypothesis remains open.

Only one secondary contrast passed in its proposed direction. On radial XSum, H saved 0.051 millinats over W. The early-by-late interaction was slightly negative on both XSum decoders. Keeping the marker exact later amplified the early effect by less than 0.05 millinats there. Neither result establishes a practical advantage for radial attention.

## All scheduled comparisons

Entries show loss saved in millinats per target, adjusted 95% interval and favorable starts out of nine. W−Q means Q loss minus W loss. Positive favors W. A star requires a positive lower limit and at least eight favorable starts.

| Contrast | Dot XSum | Dot arXiv | Radial XSum | Radial arXiv |
|---|---:|---:|---:|---:|
| W-Q | +0.98 [-0.29, 2.65] · 7 | +1.77 [-0.17, 4.19] · 7 | +0.09 [-1.95, 1.48] · 5 | +1.67 [-1.32, 3.66] · 7 |
| W-R | +0.72 [-0.60, 2.37] · 5 | +1.80 [-0.67, 4.16] · 7 | +0.44 [-1.91, 2.15] · 6 | +1.70 [-1.13, 3.98] · 7 |
| W-B | -0.67 [-9.50, 10.95] · 4 | +2.72 [-10.23, 16.78] · 5 | +0.31 [-6.15, 7.98] · 4 | +5.18 [-9.80, 20.24] · 5 |
| H-D | +1.01 [-0.27, 2.69] · 7 | +1.79 [-0.16, 4.20] · 7 | +0.14 [-1.89, 1.52] · 5 | +1.68 [-1.33, 3.67] · 7 |
| D-Q | +0.01 [-0.01, 0.04] · 6 | +0.03 [-0.01, 0.07] · 8 | +0.01 [-0.02, 0.03] · 6 | +0.04 [-0.00, 0.07] · 8 |
| H-W | +0.05 [0.00, 0.09] · 7 | +0.05 [-0.03, 0.14] · 5 | +0.05 [0.02, 0.07] · 8 ★ | +0.05 [-0.04, 0.16] · 5 |
| interaction | -0.04 [-0.06, -0.01] · 1 | -0.02 [-0.10, 0.05] · 4 | -0.05 [-0.06, -0.03] · 0 | -0.02 [-0.12, 0.05] · 5 |
| Htrue-L | -7.67 [-16.22, 3.02] · 1 | -8.22 [-23.64, 6.78] · 3 | -7.61 [-14.51, -0.57] · 2 | -4.14 [-18.38, 9.71] · 4 |

Interaction measures the early access benefit under late prediction minus the early benefit under late exact access. Htrue−L compares supervised and unsupervised training when both use the true bit throughout training and evaluation. L still trains a detached diagnostic reader.

## How can a correct reader give the wrong learning signal?

Consider two positions, one with a marker and one without. Let x and y be one component of the loss gradients arriving from downstream. With a detached gate and shared offset v the two states are h₁ + av and h₂ + bv. By the chain rule the gradient on that component of v is ax + by, omitting a common averaging factor. At initialization v is zero, so gates can change this gradient even when all the forward predictions agree.

Take x = 0.1 and y = −1. The true bit gives 0.1. A reader predicting 0.9 and 0.1 gets both labels right but gives 0.09 − 0.1 = −0.01. The larger downstream gradient on the second position overwhelms the contribution of the first.

For two positions with fixed incoming gradients, the squared discrepancy is bounded by

$$
[(1-a)x-by]^2 \le [(1-a)^2+b^2] \,(x^2+y^2).
$$

Subtract the left side from the right and the remainder is the square of $(1-a)y+bx$. Small probability errors bound the absolute change when gradient energy is bounded. The relative change can still be large when the original gradient is small.

[Four Lean statements](Offset.lean) establish the identity, bound, cancellation and sign reversal for a scalar component with given incoming gradients. [Lean 4.23.0 audit](audit.log) with warnings treated as errors found only standard axioms. These examples demonstrate possibility. They do not identify the gradient mechanism in the trained models or predict the effect of Adam.

## Audit and limits

[Plan](PLAN.md) · [All tests in nats](tests.csv) · [Loss, perplexity, top-one and interventions](scores.csv) · [Training summaries](trajectory.csv) · [Independent verification](independent.log).

The switch point came from earlier training curves on the same opened panels. Nine paired starts per decoder, 9,830,400 training targets per fit, 2,048 articles per panel and 150 targets per article. The intervals use 60,000 paired crossed draws of starts and 64 article blocks per panel with Bonferroni adjustment over 32 tests. The table rounds to two decimals. Decisions use unrounded values.

The eight jobs produced 90 records including 18 exact Q replays. All 36 paired histories agreed through the switch. The boundary hash covers decoder and reader weights, excluding Adam moments. An independent implementation reproduced all 1,280 training summaries, 56 evaluation summaries and 32 comparisons. These small-model experiments support a within-panel learning-dynamics observation. They cannot establish fresh transfer.
