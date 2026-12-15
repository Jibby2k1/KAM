# The teacher carries a signal but gives up most of the prediction gain

Changing the training target explains nearly the entire log-loss gap in this test. With identical features, observations and curvature, direct supervision beat the teacher in all 16 starts on both panels. It saved an additional **31.530 millinats per target on abstracts and 52.875 on Kubernetes**. Switching the fitting rule or which groups were included changed the mean by less than 0.23 millinats in each comparison.

Matching the teacher signal to the correct prefix did matter. It saved 1.839 and 2.740 millinats compared with rotating signals between articles. Neither the teacher nor the 50% blend met the criterion for replacing direct supervision. The 25% blend had the highest observed saving on abstracts (37.897), but trailed direct fitting on Kubernetes (54.881 versus 57.178). That comparison was descriptive.

On Kubernetes, repeated tokens accounted for 40.247 of the 52.875 millinat difference. This is a contribution per total target, not a loss per repeat. Direct fitting clipped 0.705% of observed multipliers on abstracts and 0.480% on Kubernetes. No midpoint or teacher-only Newton multipliers clipped on either evaluation panel. Consequently the [unclipped midpoint identity](../confidence-midpoint/) alone cannot predict these outcomes.

This isolates a mechanism in the auxiliary confidence reader. It does not show that direct fitting is universally preferable, that first guesses improved, or that one attention architecture won.

![Training target and fitting method](teacher.png)

## What changed in the model?

Each reader adjusts the confidence of the baseline within two groups of tokens, those already seen in the prefix and those still absent. It gets 14 standardized inputs and an intercept per group. The probability of each group stays fixed. A second decoder trained with feedback supplies a distribution over possible next tokens.

Suppose the baseline has scores x and a group-specific multiplier t. The negative log probability of the right token y is log Σ exp(txᵢ) − txᵧ. At t = 1 its slope is the baseline mean score minus xᵧ. Its curvature is the baseline score variance. Replacing xᵧ with the teacher's expected score changes only the slope. This makes it possible to test the supervision while keeping the fitted features, rows, curvature and regularization identical.

- **D** takes one Newton step with the true token. **To** uses the teacher expectation on exactly the same rows. **Swap** rotates the teacher slope among articles at fixed position and observed group.
- **M25, M50, M75** use 25%, 50% and 75% teacher weight. Their coefficients interpolate exactly before clipping. Their losses need not interpolate.
- **Ro** regresses directly onto the best finite scale for matching the teacher in forward KL, still on the observed group. **Ra** uses both groups at every position and recovers the original imitation reader. **Ta** applies Newton fitting to both groups. All slope penalties are 0.01, with unpenalized intercepts and final multipliers clipped to [0.25, 2].

## Where does the difference come from?

Values are millinats saved per total target. Positive numbers favor the move. Every column adds to the same total along either route, apart from rounding.

| Change | Abstracts | Kubernetes |
|---|---:|---:|
| Replace true tokens with teacher expectations | -31.530 | -52.875 |
| Fit finite scales instead of taking a local step | -0.079 | -0.123 |
| Include both groups when fitting finite scales | +0.138 | +0.229 |
| Alternate path, include both groups first | +0.104 | +0.214 |
| Alternate path, fit finite scales second | -0.045 | -0.107 |
| Combined change from direct to original imitation | -31.471 | -52.769 |

## Frozen comparisons

A comparison qualifies only when the first method saves at least one millinat per target, its simultaneous lower bound exceeds zero and at least 13 of 16 starts favor it on each panel. A teacher effect requires To to beat D, Swap and B. A midpoint advantage requires M50 to beat both endpoints. B is the calibrated baseline.

| First vs second | Abstracts, interval | Kubernetes, interval | Starts, A / K | Both pass |
|---|---:|---:|---:|---|
| To vs D | -31.530 [-43.633, -19.805] | -52.875 [-66.996, -39.342] | 0 / 0 | No |
| Ro vs To | -0.079 [-0.164, 0.003] | -0.123 [-0.208, -0.042] | 0 / 0 | No |
| Ra vs Ro | 0.138 [0.064, 0.222] | 0.229 [0.145, 0.329] | 16 / 16 | No |
| Ta vs To | 0.104 [0.041, 0.171] | 0.214 [0.123, 0.324] | 16 / 16 | No |
| Ra vs Ta | -0.045 [-0.137, 0.040] | -0.107 [-0.222, -0.001] | 3 / 1 | No |
| To vs Swap | 1.839 [1.517, 2.173] | 2.740 [2.360, 3.160] | 16 / 16 | Yes |
| M50 vs D | -1.427 [-7.379, 4.712] | -12.501 [-19.609, -5.411] | 2 / 0 | No |
| M50 vs To | 30.103 [23.809, 37.034] | 40.375 [33.336, 47.896] | 16 / 16 | Yes |
| To vs B | 3.211 [2.667, 3.793] | 4.302 [3.739, 4.936] | 16 / 16 | Yes |
| D vs B | 34.741 [22.616, 47.302] | 57.178 [43.268, 71.813] | 16 / 16 | Yes |

These panels were previously examined. Fitting used 128 separate abstracts. Evaluation used another 128 abstracts and 100 Kubernetes articles with 150 targets each. We averaged dot and radial queries crossed with hard and smoothed training after 512 updates. Intervals resample starts and articles or connected groups (82 for Kubernetes) jointly, with 50,000 paired draws per panel and Bonferroni adjustment across 20 comparisons. The endpoint difference D to Ra is descriptive. Neither a fully optimized supervised fit nor new-source transfer is tested here.

[All native scores](metrics.csv) · [Seen and new contributions](contributions.csv) · [All intervals](gates.csv) · [External comparison](../ropensci-confidence/)

## Verification

The 25 single-GPU jobs used 3,509 allocated L4 seconds. Replay checked all 32 state files and an independent implementation reconstructed each comparison using the sum of seen and new contributions. All 20 interval and decision checks agreed. The original imitation scores reproduced to within 10⁻⁸ nats per window. The conditional loss columns exclude the unchanged group loss. The file labels dev and fresh refer to the abstract and Kubernetes evaluations, respectively, both previously opened.

[Lean calculation](LinearTarget.lean) and [axiom audit](LinearTarget.log) verify linear interpolation given the same injective normal-equation operator. The proof assumes injectivity. It does not prove the floating-point solve exact. The numerical replay checked the solved coefficients against the predicted interpolation.
