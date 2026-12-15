# Where did the prediction gain come from?

**A training signal about repetition transferred to a fresh publisher.** Across 100 Kubernetes articles, letting that signal change decoder training improved the complete predictor in all 16 paired starts. The gain was small, about 1% lower perplexity. Both dot and radial attention benefited. This comparison gives us a reason to study history feedback, with no demonstrated special advantage for radial attention.

![How a small component of the score change reproduces most of the raw loss improvement](movement.svg)

## What changed during training?

At every position split the 2,046 token types into those already in the prefix and those still new. A nine-feature reader adds one number to every new token's score. The detached model B learns the reader with decoder scores held fixed for that gradient, and trains its decoder on ordinary scores. Model R trains its decoder through the adjusted scores. The auxiliary reader is removed for evaluation. Each pair shared initialization, examples and optimization budget. The design crosses dot and radial queries with hard and transition-smoothed targets. Each fit used 512 updates of 32 windows with 150 targets each, 2,457,600 target presentations including repeats.

There is a useful paradox here. Adding the same number to every new token cannot reorder those tokens at that step. Yet it changes their total probability. For token i the cross-entropy gradient in its score is pᵢ minus the target indicator. Replacing p with adjusted probabilities changes the gradient by exactly the probability difference. The next decoder update can therefore change rankings even after the reader is removed.

## The locked test

We froze selection before scoring. From 777 pinned Kubernetes blog entries, historical overlap screening and a final review left 100 article prefixes, 15,000 targets, grouped into 82 connected components by author or text. We checked against 439,252 historical sequences. Unknown aliases and text outside the archive remain possible. Scales and group predictors came from 128 separate abstract windows. No Kubernetes labels were used to fit them.

Token loss equals the cost of choosing the right group plus the cost of the right token within it. Holding the group odds equal isolates the second term. Below, positive means millinats saved per target by R. The [signed source table](contrasts.csv) uses the reverse convention, R minus B.

| Comparison | Saving | Simultaneous 95% interval |
|---|---:|---:|
| Raw, common group odds | 27.915 | 24.694 to 31.109 |
| Shared conditional scale, common odds | 11.967 | 9.791 to 14.169 |
| Separate conditional scales, common odds | 9.175 | 7.122 to 11.246 |
| Separate conditional scales, own fitted odds | 9.968 | 7.962 to 11.978 |
| Separate full-loss scales, own fitted odds | 10.519 | 8.426 to 12.615 |
| Group term alone | 0.792 | 0.532 to 1.068 |

The conditional and complete decisions required rows three and four respectively, at least one millinat, a positive lower bound and at least 13 favorable starts. Both passed with 16. The group term missed the magnitude criterion. Because the means are rounded, the displayed sum can differ by 0.001. Intervals use 50,000 crossed paired draws of starts and components with all constituent articles retained and six Bonferroni comparisons. An independent calculation summed by component before resampling and agreed on all six decisions and intervals.

| Complete predictor, row four | NLL | Perplexity | Accuracy | MRR | Brier |
|---|---:|---:|---:|---:|---:|
| Detached | 5.29866 | 200.07 | 11.894% | 0.19884 | 0.95101 |
| Feedback | 5.28869 | 198.08 | 12.019% | 0.19999 | 0.95009 |

Perplexity is exp(mean token loss). Settings have equal weight. Seen tokens contributed 8.659 millinats and new tokens 1.308 per total target. The latter interval included zero. The difference in feedback savings between radial and dot was −0.648 [−2.969, 1.643]. Those breakdowns are exploratory.

## How can a small movement do most of the work?

Center baseline scores x and the score change d within each group using baseline probabilities p. Project d onto x with coefficient Eₚ[xd] / Eₚ[x²], using zero when variance is at most 10⁻¹⁴. The scale edit adds only this multiple of x. The other edit adds only the remainder. Score each separately on the true token's group. A separate scale is allowed for every prefix and group, using both decoders. This is a diagnostic intervention, impractical as a one-model predictor.

* The scale direction accounted for **15.68%** of average squared movement in the local Fisher metric. Its implied scale stayed positive, preserving rank. This edit alone saved **27.10** [24.38, 30.10] millinats.
* The remaining directions accounted for **84.32%** and saved **0.79** [−1.73, 3.27] alone. The full change switched the top within-group choice on **10.77%** of positions. Changing a preference and predicting better are distinct.
* The finite interaction saved 0.020. Orthogonal directions in a local metric need not have additive log losses. The isolated edits concern raw scores. They do not decompose the separately calibrated gain. A single global calibration cannot reproduce a different scale at every prefix.

These nine exploratory comparisons use a separate Bonferroni family on the same paired draws. The raw-score decomposition cannot locate a neural circuit. The book study used a different calibration objective, so the source difference alone cannot explain differences between studies.

[All metrics](metrics.csv) · [Raw geometry](geometry.csv) · [Exploratory intervals](explore.csv) · [Projection proof](proof/Tangent.lean) · [Audit](proof/Tangent.log) · [Finite KL identity](proof/Information.lean) · [Audit](proof/Information.log) · [Derivation](GEOMETRY.md)

The metrics table reports derivatives before group adjustment. Exploration reports R minus B for losses, accuracy and reciprocal rank as fractions. All historical replay checks passed across 32 state files, 25 L4 jobs and 2,823 GPU seconds. One publisher and a small decoder constrain generalization. This does not establish a general pretraining advantage.

[Article-level sensitivity checks](sensitivity/README.md) · The isolated raw scale edit helped on all 100 article averages. The recovery ratio was 97.09% [91.23%, 103.59%].
