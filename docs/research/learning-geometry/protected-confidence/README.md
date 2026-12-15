# Can a model keep every first choice while improving perplexity?

Yes on these two opened panels. This still failed our adoption rule. Preserving the winner protects accuracy but leaves many ways to allocate too much or too little probability elsewhere. On Kubernetes the squared probability error (Brier loss) increased by 0.001341. Its simultaneous interval [0.000411, 0.002375] lies above our 0.0001 tolerance. On abstracts the upper bound was 0.001747, also too high.

## The crossing calculation

The calibrated and directly fitted predictions put the same total probability on the seen group and on the new group. Their within-group rankings agree. A probability mixture preserves those internal rankings. Only the two group leaders can exchange first place.

Call the baseline leader’s advantage over the other group's leader a, and the corresponding difference at the direct fit b. At mixture weight t the advantage is a + t(b − a). If a is positive and b is nonpositive, equality occurs at t = a/(a−b). We take 99.9% of that step, leaving 0.1% of the old margin. With a positive margin at both ends use the full step. For a tied starting margin keep the original probabilities. A numerical check reverts to baseline if the winner changes. No numerical fallback was needed.

[Lean](RankMix.lean) checks the affine gap, preservation of weak order, strict crossing condition, buffered margin and per-coordinate Brier identity. [Axiom audit](RankMix.log) uses Lean 4.23.0 with warnings as errors.

## Full-vocabulary evaluation

| Data | Change | Loss | Perplexity | Accuracy | Brier | Winners changed |
|---|---|---:|---:|---:|---:|---:|
| Abstracts | Calibrated | 4.98346 | 145.98 | 14.437% | 0.933381 | 0.000% |
| Abstracts | Direct | 4.94872 | 140.99 | 14.074% | 0.934160 | 11.834% |
| Abstracts | Protected | 4.94881 | 141.01 | 14.437% | 0.934011 | 0.000% |
| Abstracts | Half | 4.94966 | 141.13 | 14.302% | 0.933023 | 5.488% |
| Abstracts | Constant | 4.94741 | 140.81 | 14.108% | 0.933950 | 11.071% |
| Abstracts | Shifted | 4.94978 | 141.14 | 14.103% | 0.934050 | 11.031% |
| Abstracts | Imitation | 4.98019 | 145.50 | 14.437% | 0.933180 | 0.185% |
| Kubernetes | Calibrated | 5.42462 | 226.93 | 11.101% | 0.953765 | 0.000% |
| Kubernetes | Direct | 5.36744 | 214.31 | 10.763% | 0.955206 | 11.379% |
| Kubernetes | Protected | 5.36997 | 214.86 | 11.101% | 0.955106 | 0.000% |
| Kubernetes | Half | 5.37628 | 216.22 | 10.968% | 0.953896 | 5.415% |
| Kubernetes | Constant | 5.36706 | 214.23 | 10.792% | 0.954992 | 10.691% |
| Kubernetes | Shifted | 5.36952 | 214.76 | 10.793% | 0.955060 | 10.620% |
| Kubernetes | Imitation | 5.42021 | 225.93 | 11.103% | 0.953637 | 0.197% |

The protected method saved 34.657 [24.623, 45.299] and 54.654 [42.859, 67.259] millinats per target, respectively. These are 99.8% and 95.6% of the direct savings. A constant mixture using the mean weight on calibration data had lower log loss on both panels and changed winners. Protection beat shifting the weight between articles only on abstracts. Placement superiority failed.

## Where did the two metrics disagree?

Over 99.9% of direct winner changes moved from an already seen token to a new one. On Kubernetes, predictions whose top choice stayed the same even with direct fitting accounted for 46.35 of 54.65 millinats saved and about 0.00126 of the 0.00134 Brier increase. Preventing swaps cannot repair that part.

For probability vectors p and q and a one-hot target, the mixture's Brier loss equals the weighted endpoint losses less t(1−t)‖p−q‖². The mean subtraction was only 0.0000334 on abstracts and 0.0000237 on Kubernetes. The weights vary by example, so endpoint means alone cannot reproduce this calculation.

Grouping by baseline surprise within the correct group gives another view. On Kubernetes, targets at least five nats surprising contributed about 58.90 millinats of savings per total target. Targets below two nats contributed −9.92. Those bins use the observed token and are descriptive only.

## Scope

Previously examined 128 abstract windows and 100 Kubernetes articles with 150 positions each. Separate 128 calibration windows. Sixteen starts, four equally weighted settings, 25 L4 jobs and 3,515 allocated GPU seconds. Aggregation uses crossed start and article or connected-component resampling (82 Kubernetes groups), 50,000 draws, eight simultaneous comparisons. An independent calculation reproduced each interval. All original winner identities matched across 2,188,800 model-position decisions. This is a count of repeated evaluations, not independent examples.

[Full metrics](metrics.csv) · [Comparisons](gates.csv) · [Partition contributions per total target](partition.csv). The files label abstracts dev and the earlier Kubernetes panel fresh. In the partition file NLL and Brier contributions are baseline minus edited loss. Groups stable and switched use the direct endpoints. The two switch directions subdivide switched. The four surprise bins are a separate partition.
