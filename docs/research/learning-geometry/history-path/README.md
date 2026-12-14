# How much history reaches the extra readout?

[Interactive receptive field](https://www.raulv.dev/KAM/results.html#history-path) · [Formal derivation](locality.md) · [Scorecard](../../BENCHMARKS.md)

In the [paper exchange experiment](../context-credit/README.md), borrowing the size of another paper’s score change preserved most of the gain. Borrowing its direction erased the gain. A simpler explanation remained. Maybe the last word piece alone points in the right direction.

We separated the information given to the extra readout from the information given to the existing language model. For a prefix ending at position i, the base model predicts from all available input IDs. The extra head receives a second hidden state recomputed from the last k IDs at their original positions. It makes a rank-16 score change. As in the [previous experiment](../output-geometry/README.md), we remove its component in the centered vocabulary matrix’s column space. We preserve every already-seen token probability and total mass assigned to unseen tokens. Those operations still use the full prefix. **The restriction applies only to the extra score vector.**

## Isolation matters

If two layers each see four positions, their combined reach can be seven positions before any local preprocessing. At sufficiently late positions, the local embedding can add another input, giving eight. Recomputing every hidden state inside a four-token suffix enforces a four-token limit. We retained absolute positions and recomputed local flags at the new boundary. We checked restoration against the full implementation, agreement on short prefixes and invariance to changes outside the suffix on fixtures.

[History.lean](History.lean) proves general locality results and a bound for the flag condition. The proof does not establish that a trained network uses its maximum possible reach. [Axiom audit](audit.log) · [Verification instructions](locality.md)

## How much of the prediction benefit survives?

![Fraction of readout gain retained by the last k inputs and uncertainty at late positions](history.png)

The original development set contains 256 abstracts, each contributing 150 next-token predictions. At 38,400 targets per start, the full correction saved 8.64 and 8.52 millinats per target for dot and radial attention. All gains include zeros on already-seen targets. The table reports the ratio of the mean saving at each length to the corresponding full-context saving.

| Available input IDs | Dot | Radial |
|---:|---:|---:|
| 1 | 50.1% | 51.2% |
| 2 | 76.3% | 74.9% |
| 4 | 84.1% | 81.7% |
| 8 | 89.1% | 87.3% |
| 16 | 94.1% | 92.8% |
| 32 | 97.7% | 97.0% |
| 64 | 99.6% | 99.3% |

Averaging all positions includes early predictions where the two models being compared see identical inputs. For positions 101–150, every prefix is long enough to distinguish full history from 64 IDs. The additional saving there was 0.075 [−0.100, 0.243] and 0.140 [−0.060, 0.329] millinats. These intervals leave the benefit beyond 64 unresolved. They do not establish equality. Truncation also changes the distribution of hidden states, which motivates the retraining controls.

[Window scores](windows-scores.csv) · [Position curves](positions.csv) · [Paired tests](windows-tests.csv) · [Plot code](plot.py)

## Can a retrained head do as well with one token?

We ran two copies of the 35,808-parameter head from identical initialization and optimizer state. The pointwise copy sees the current ID at its absolute position. It uses the same frozen model weights at each stage with both layers restricted to the diagonal and the neighboring embedding and flag disabled. Both copies trained online for 384 updates and replayed the last 128 batches against the frozen base. Only the additional readout’s inputs change. The base model still sees history.

| Training input | Evaluation input | Dot | Radial |
|---|---|---:|---:|
| Full | Full | 8.64 | 8.52 |
| Full | Pointwise | 4.33 | 4.36 |
| Pointwise | Full | 5.33 | 4.69 |
| Pointwise | Pointwise | 5.12 | 4.68 |

All entries are millinats saved per target. Retraining improved the point estimate over truncation, but both intervals for recovery crossed zero. The full model beat the pointwise refit by 3.51 [2.22, 4.82] and 3.85 [2.58, 5.15]. All 16 starts agreed. This demonstrates value from history relative to this matched refit. A different function of the last token might do better.

[Training and evaluation crosses](point-scores.csv) · [Tests](point-tests.csv). FF means full for training and evaluation. The repeat and first rows classify the current input ID by whether it had previously appeared, independently of the target.

## Which path carries the gain?

We switched on or off three inputs to the frozen readout, testing all eight combinations. Local preprocessing includes the neighboring embedding and flag together. Each attention layer can independently read earlier positions or only its own position. We averaged the benefit of adding each channel over all six possible orders, the Shapley value for this experiment.

| Channel | Dot credit | Radial credit | Dot loss if removed | Radial loss if removed |
|---|---:|---:|---:|---:|
| Local preprocessing | 1.53 | 1.49 | 1.91 | 1.94 |
| First attention layer | 1.53 | 1.51 | 1.93 | 2.05 |
| Second attention layer | 1.25 | 1.17 | 1.57 | 1.62 |

The credits add up to the full versus pointwise gain before rounding. The removal effects overlap because channels interact. Both credit and removal were positive for each channel. The difference between attention layers remained uncertain. The swap design leaves the neighboring embedding and flag contributions bundled.

[Eight paths](channels-scores.csv) · [Tests](channels-tests.csv)

## A stronger baseline using counts

For the current ID x, count next-ID transitions on the actual final training stream of 4,096 windows × 150 targets. Let N be the row total, T the number of distinct next IDs and u the global unigram distribution with a half-count added to every ID. The interpolated Witten–Bell estimate is

    c(y | x) = (count(x,y) + T u(y)) / (N + T).

Use u for an unseen row. Condition c on the eligible IDs, then mix 1/8 of this probability distribution with 7/8 of the base conditional distribution. The readout and the counts both preserve the total mass available for those IDs. Replacing the entire conditional distribution with counts lost about 328 millinats per target for each attention rule. Mixing only 1/8 improved both.

The count table uses separate storage for up to 2,046² entries and summaries. A separate learned control uses a normalized token embedding without position or attention as the extra head’s input. It has the same 35,808 trainable parameters as the dynamic readout. The dynamic readout beat both the raw and projected learned controls but lost to the mixture. Its five-comparison criterion failed. A count-based log-ratio direction projected and rescaled to the learned edit’s length also hurt. That control uses the dynamic length and tests direction only.

[Bigram controls](bigram-scores.csv) · [Tests](bigram-tests.csv)

## What happens when we use both?

We applied the same 1/8 conditional mixture to each protected prediction. Positive numbers below are millinats saved per target against the unedited base, averaged over 16 starts. The primary comparison uses abstracts. The three other panels are descriptive.

| Source | Attention | Extra readout | Count mixture | Both | Readout added to count mixture |
|---|---|---:|---:|---:|---:|
| wire | dot | 0.96 | 2.40 | 2.27 | -0.12 |
| wire | radial | 0.79 | 2.72 | 2.43 | -0.29 |
| bill | dot | 1.13 | 9.48 | 9.82 | +0.34 |
| bill | radial | 1.26 | 9.36 | 9.80 | +0.44 |
| books | dot | 20.53 | 132.22 | 148.35 | +16.13 |
| books | radial | 20.33 | 132.44 | 148.46 | +16.01 |
| articles | dot | 8.64 | 72.44 | 78.69 | +6.25 |
| articles | radial | 8.52 | 73.95 | 80.05 | +6.10 |

On abstracts, adding the readout to the count mixture saved 6.25 [4.93, 7.57] and 6.10 [4.79, 7.40] millinats. Both gains were positive in every start. Relative to blending counts with the pointwise refit, using the full readout saved 2.10 [1.02, 3.20] and 2.26 [1.21, 3.36]. The joint benefit fell below the sum of separate benefits. That difference alone cannot identify redundant representations. Interpolation also reduces the weight placed on the neural prediction.

For an eligible target with count-to-neural probability ratio r, the log gain from the 1/8 mixture is log((7 + r)/8). When r is zero, the penalty is at most log(8/7), about 0.134 nats. When r is nine, the mixture doubles the neural target probability and saves log 2, about 0.693 nats. This asymmetry can make a weak standalone model valuable in a mixture. Whether it helps on actual data depends on the whole distribution of r.

[Combination scores](countmix-scores.csv) · [Tests](countmix-tests.csv) · [Worked derivation and 15 Lean results](blend.md)

## Is the benefit just smoothing?

We kept the weight at 1/8 and changed the source of the probability mass. The shuffled version assigns a different predecessor’s row within bands of 32 IDs sorted by training count, with a final band of 30.

| Distribution added to base | Dot | Radial |
|---|---:|---:|
| Uniform over eligible IDs | 25.59 | 25.94 |
| Training unigram | 25.30 | 26.65 |
| Shuffled bigram rows | −28.90 | −28.25 |
| Correct bigram rows | 72.44 | 73.95 |

The correct rows beat unigram interpolation by 47.14 [41.01, 53.27] and 47.30 [41.18, 53.40] millinats per target. They beat every alternative in every start. Generic smoothing accounts for some of the improvement. The predecessor also matters.

Among 614,400 target and start combinations per attention rule, about 4.2% met both conditions below.

1. The ordered pair of current and next IDs had occurred in the final training pass.
2. The conditional base model gave the true next ID less probability than a uniform guess among eligible IDs.

These predictions contributed 44.07 of 72.44 and 45.01 of 73.95 millinats per target, around 61% of the net gain. This decomposition uses the answer. It cannot tell us at prediction time when to switch. Repeated targets across starts are not independent observations.

[Controls](backoff-scores.csv) · [Tests](backoff-tests.csv) · [Strata](backoff-cells.csv) · [Sensitivity](backoff-sensitivity.csv)

## Scope

All tests here use the same development abstracts. The earlier new-journal experiment tested the geometric correction alone. The count comparison needs independent replication. Neither experiment here tests a radial advantage. No matched memory or latency claim follows.

Each test used 100,000 paired bootstrap draws crossing training starts with whole papers. Two-sided percentile tails used 0.025 divided by the number of comparisons in the family. The family sizes were 56 for window length, 10 for pointwise retraining, 16 for channel effects, 10 for bigram alternatives, 10 for combinations and 8 for smoothing. A decision additionally required agreement in at least 13 of 16 starts and every paper deletion. Adjustment applies within each family.
