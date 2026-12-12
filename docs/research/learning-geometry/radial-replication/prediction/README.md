# When does moving a prediction hurt?

[Independent source transfer](../domain/README.md)

**After recovery on PubMed, early disruption changed the predicted distribution more than late disruption. Part of the change helped the observed tokens, offsetting some of the cost.** News showed no reliable early disadvantage across starts. These are the same models and articles as the [controlled timing comparison](../clock/README.md).

![Prediction changes and observed loss](prediction.png)

## A worked example

Start from a 70% probability of the correct next token in a two-token vocabulary. Increase its logit by one. Its probability rises to 86.4%. The distribution moved by 0.090 nats of KL divergence. The correct token gained 1.0 logit while the starting distribution expected a gain of 0.7. The observed token term is therefore −0.300 nats. Adding the terms gives −0.210 nats, an improvement. [Try moving the logit](https://www.raulv.dev/KAM/results.html#prediction-gap).

## What the trained models did

Each entry is a mean in millinats per predicted token, measured relative to uninterrupted training at the same update. The last column is the sum of the two components before rounding. Positive loss change means worse prediction.

| Source and disruption | Distribution change (KL) | Observed token term | Excess loss |
|---|---:|---:|---:|
| News early | 0.938 | +0.269 | +1.207 |
| News late | 0.961 | +0.322 | +1.283 |
| PubMed early | 3.800 | −0.360 | +3.440 |
| PubMed late | 1.071 | +0.843 | +1.914 |

On PubMed the early-minus-late excess loss of **+1.525** breaks down into **+2.729** of distribution change and **−1.204** from the observed tokens. Both orders gave the same signs. This is an accounting identity. It cannot tell us which circuit caused the change.

On news, the early intervention left the first-layer key matrix 15.8% away from clean versus 10.9% for the late intervention. Yet the two output divergences were close. On average the larger relative weight displacement corresponded to slightly less output drift here. The two orders disagreed about the direction. This illustrates why a norm in weight space alone can give a misleading picture of learning.

### How stable are the differences?

Early minus late after 128 recovery updates. These conditional intervals separately resample either 32 contiguous article blocks or nine paired starts. We averaged the two orders inside every start, used 20,000 draws per axis and adjusted both tails to .05/16 for the eight intervals.

| Source | Component | Mean | Article interval | Start interval |
|---|---|---:|---:|---:|
| News | KL | −0.023 | [−0.036, −0.009] | [−0.253, 0.213] |
| News | Observed token | −0.053 | [−0.165, 0.064] | [−0.394, 0.216] |
| PubMed | KL | +2.729 | [2.618, 2.849] | [1.074, 4.863] |
| PubMed | Observed token | −1.204 | [−1.438, −0.987] | [−2.245, −0.322] |

Only PubMed KL cleared the positive-component rule. The negative PubMed term offsets 44% of the KL gap in the sample means. This fraction is descriptive. The decomposition uses the uninterrupted model as reference throughout. It measures no mutual information between inputs and labels.

## Is local curvature informative?

The Fisher quadratic in logit space predicts the KL cost from the variance of the logit change under the clean prediction. We tested it at the end of each disruption and after recovery. Errors are in millinats per target. The last column divides the mean absolute per-token error by mean KL, so positive and negative errors cannot cancel.

| Source | Window | Point | KL | Quadratic minus KL | Absolute error | Relative error |
|---|---|---|---:|---:|---:|---:|
| News | Early | Switch | 0.589 | −0.0002 | 0.0104 | 1.77% |
| News | Early | Recovery | 0.938 | −0.0062 | 0.0314 | 3.34% |
| News | Late | Switch | 1.593 | −0.0024 | 0.0291 | 1.82% |
| News | Late | Recovery | 0.961 | +0.0001 | 0.0154 | 1.60% |
| PubMed | Early | Switch | 2.506 | −0.0080 | 0.1884 | 7.52% |
| PubMed | Early | Recovery | 3.800 | −0.0753 | 0.2451 | 6.45% |
| PubMed | Late | Switch | 2.411 | −0.0002 | 0.0579 | 2.40% |
| PubMed | Late | Recovery | 1.071 | −0.0029 | 0.0171 | 1.60% |

All eight comparisons passed the 10% diagnostic threshold. This approximation uses both models' logits. It estimates distribution change for these perturbations. It does not forecast a future optimizer step or establish that a Fisher-based optimizer improves learning.

## Geometry of prediction changes

At a fixed prefix let clean logits be z, perturbed logits z+v, and clean and perturbed softmax distributions p and q. For observed token y,

    NLL(q,y) − NLL(p,y) = KL(p || q) + E_p[v] − v_y.

This is an identity per example. The first term is prediction drift. The second is the signed first-order term, which measures whether the realized token gained more logit than expected under p. The second term need not vanish on held text. The clean model supplies the reference distribution.

[Lean](Prediction.lean) verifies the finite weighted-sum identity for normalized weights and logits with arbitrary normalizing constants. Instantiating the constants as log partition functions gives the expression above. It also checks the weighted mean shift and centered variance identities. [Audit](Prediction.audit) used Lean 4.23 with warnings as errors and standard axioms. No analytic remainder theorem is claimed as machine checked.

For A(t)=log sum exp(z+tv), the first derivative is the mean of v under the tilted probabilities, the second its variance, and the third the centered third moment. KL(p || q) equals A(1)−A(0)−A′(0), or the integral of (1−t)A″(t) from zero to one. The local quadratic is Var_p(v)/2. The absolute error is at most (max v−min v)^3/6 by Taylor's theorem since each centered value lies within the range in absolute value. This bound is often loose. Check actual error alongside it.

[Fixture](geometry.py) passed 1,200 synthetic cases including logit shifts.

## Scope and replay

These opened within-source panels contain 2,048 articles each with 150 targets per article and a vocabulary of 2,046 tokens. Each 1.71M parameter model saw 4,915,200 training targets. Swaps used updates 129–256 or 641–768 with the same flat learning rate. The comparison includes two counterbalanced orders and nine paired starts on each source. The orders reuse the same examples. The individual training targets and repeated measurements are dependent.

The 18 single-L4 tasks used 1,684 allocated GPU seconds. We reproduced 864 checkpoint hashes and 108 complete held loss arrays. Across 44,236,800 repeated token comparisons the largest algebraic discrepancy was below 4 × 10⁻¹⁵ nats. Every paired per-article loss agreed with the earlier run within 3 × 10⁻¹⁵ nats.

[Protocol](PLAN.md) · [Training](scale.py) · [Replay](replay.py) · [Decomposition](geometry.py) · [Aggregate data](prediction.npz) · [Statistics](analyze.py) · [Plot](chart.py)

Run `python analyze.py` with NumPy, `python chart.py` with Matplotlib and `python geometry.py` with PyTorch. Array x indexes source, start, order, window, measurement time, 64-article block and metric (loss difference, KL, observed token term, Fisher quadratic, absolute per-token approximation error). Training requires CUDA and screened inputs.
