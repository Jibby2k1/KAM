# Correct context helps a combined forecast on fresh web pages

We asked whether a network learns a better contribution to a count model when its training signal reflects the specific phrase preceding each word. The test used 2,048 previously unassigned web families from a known C4 shard. Each contributed one 151-token prefix and 150 next-token targets. All six primary comparisons passed for both loss and log rank.

![Full training relative to three controls on the web panel](transfer.png)

## What improved?

Every combined forecast gives equal probability weight to the same count table and a network. Only the network training rule changes. Perplexity is the exponential of mean calibrated loss. Lower is better.

| Scorer | Ordinary blend | Context-trained blend | Network alone, ordinary → context | Blend top-one, ordinary → context |
|---|---:|---:|---:|---:|
| Dot | 141.77 | 140.46 | 196.71 → 200.78 | 15.556% → 15.544% |
| Radial | 141.49 | 140.22 | 196.58 → 200.95 | 15.571% → 15.563% |

The count model alone reached 171.62 perplexity. Combining predictors accounts for most of the gain. Changing training then lowered blended perplexity by about 0.9% for either scorer. The standalone network lost ground on loss, log rank and top-one accuracy. Blended top-one accuracy was unresolved against ordinary training and lower than with unigram training for both scorers.

## Does the phrase matter?

Let p be the neural probability of the observed token and c its count probability estimated on other training folds. Multiply the ordinary gradient by (1 + p/(p + c))/2. For example, when p = 0.03 and c = 0.09, the multiplier is 0.625. With c = 0.01 it rises to 0.875. This keeps more of the gradient when the network contributes a larger share.

We replaced c with token frequency alone or with a shuffled score from another occurrence in the same token, source and fold group. Shuffling changed 4,778,861 of 4,915,200 values. The table reports how many millinats per target the full rule saved over each training control when both use the count table at evaluation.

| Training control | Dot | Radial |
|---|---:|---:|
| Ordinary | 9.28 [8.19, 10.71] | 9.02 [8.04, 10.18] |
| Token frequency | 8.48 [6.22, 10.79] | 7.55 [5.62, 9.56] |
| Shuffled | 10.05 [8.60, 11.53] | 9.99 [8.62, 11.35] |

The training rule transferred to these screened families. This comparison cannot establish a benefit specific to radial attention, deliberate specialization, or improvement to a standalone language model.

## What was held out?

The training corpus, validation procedure and models stayed fixed. The 2,048-family panel supplied 307,200 targets from English C4 validation shard seven. Screening covered family names, known platforms and exact matches of 32 pieces, 13 words and 64 normalized bytes against historical windows. Family labels are proxies. They cannot rule out shared ownership, semantic overlap or unrecorded exposure.

Each fit processed 19,660,800 targets including repeats over 4,096 updates. We crossed six starts and four orders and jointly resampled starts, orders and families 50,000 times. Intervals adjust for 60 comparisons. The primary gate required positive adjusted lower bounds on loss and log rank, at least one millinat of mean loss saving, and positive margins on both metrics for all orders and at least five common starts. Both scorers had to pass against all three controls. Accuracy was assessed separately. The 24 jobs used 14,844 L4 seconds. All 192 training paths and archived CORDIS checks passed.

[All scores](scores.csv) · [Count alone](count.csv) · [All intervals](tests.csv) · [Decisions](decision.log) · [Independent audit](independent.log)
