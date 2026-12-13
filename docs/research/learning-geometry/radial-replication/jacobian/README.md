# The gain followed the values seen during training

Even when we forced both models to use nonnegative attention at inference, the model trained with signed attention predicted the next token a little better. This held for both dot and radial scoring. The crossed experiments narrow the explanation. **Using signed values during training helped under either local derivative. Changing only the derivative had different effects depending on the forward rule.**

![Training rules crossed under two inference settings](split.png)

## A comparison that keeps inference the same

S permits signed weights and C clamps the current weight at zero when it would be negative. The two letters name the forward and backward training rules in that order. Perplexity is the exponential of mean calibrated loss across 24 paired fits. Lower is better.

| Training | Dot, infer S | Dot, infer C | Radial, infer S | Radial, infer C |
|---|---:|---:|---:|---:|
| SS | 101.52 | 101.54 | 101.39 | 101.40 |
| SC | 101.69 | 101.54 | 101.55 | 101.42 |
| CS | 102.87 | 101.92 | 102.66 | 101.78 |
| CC | 101.97 | 101.74 | 101.81 | 101.60 |

Look down the last column. Both SS and SC train with signed values. They finish at 101.40 and 101.42, even though they use different local derivatives. Both beat CC at 101.60. CS uses signed derivatives with clamped forward values and reaches 101.78. This comparison shows why simply substituting a signed derivative for the ordinary one is a poor explanation of the training gain.

## Registered estimates

Each entry is in millinats per token with an adjusted interval. The forward column averages the loss of training with clamped values minus signed values over both backward rules. The backward column uses the analogous difference for the derivative. The final column compares the ordinary models under a common inference rule.

| Scoring and inference | Forward | Backward | CC minus SS |
|---|---:|---:|---:|
| Dot S | 8.00 [6.62, 9.10] | −3.57 [−4.22, −2.72] | 4.43 [3.54, 5.32] |
| Dot C | 2.82 [1.71, 3.78] | −0.87 [−1.45, −0.28] | 1.94 [0.76, 3.37] |
| Radial S | 7.47 [6.14, 8.40] | −3.33 [−4.48, −2.40] | 4.14 [3.32, 4.95] |
| Radial C | 2.76 [1.62, 3.77] | −0.75 [−1.33, −0.21] | 2.01 [0.60, 3.18] |

The forward effect and CC minus SS cleared the joint criterion. The backward effect under clamped inference fell below the registered one-millinat minimum. The interaction (CC − CS) − (SC − SS) was negative across all four tests. For example, with signed dot inference, changing the derivative from signed to clamped increased loss by 1.66 with signed values but reduced loss by 8.80 with clamped values. The average backward effect conceals this reversal.

## Could one layer have compensated for the other?

We simultaneously clamped both layers of the trained SS model and kept the original temperature fixed. Relative to intact inference, loss changed by −1.21 [−2.66, 0.14] for dot and −1.13 [−2.75, 0.53] for radial. The extra change beyond adding the two single-layer effects was +0.004 [−0.055, 0.071] and −0.021 [−0.075, 0.037]. We found little evidence of a large hidden interaction. The two-layer rotated controls increased loss by 1.81 and 1.87 respectively.

Why do the fixed-temperature and recalibrated point estimates differ? In a [secondary analysis](secondary.csv), refitting temperature on development after clamping added 1.42 and 1.25 millinats on the evaluation text. That left changes of +0.22 and +0.12 relative to intact SS. Both secondary intervals include zero. This is a separate exploratory family of 20 paired comparisons with its own Bonferroni adjustment. Neither analysis establishes equivalence.

## Geometry during learning

![Representation changes through seven checkpoints](timing.png)

At the last checkpoint the mean second-layer gate coefficient was −0.298 for SS and −0.394 for CS. The latter had stronger latent subtraction, yet performed worse. On the small probe the average final geometry similarity to SS exceeded 0.999 for every other training rule in each layer. A broadly similar pattern of inner products can coexist with measurable prediction differences. This probe does not tell us which features explain the loss gap.

## Reading the experiment

The [previous experiment](../subtract/README.md) found a small predictive gain from allowing negative current-token weights during training. Here **S** allows signed weights and **C** clamps negative weights to zero while preserving the proportions of earlier tokens.

Each training rule has two letters. The first selects the value passed forward. The second selects the local derivative used to send gradients backward. SS and CC use ordinary differentiation. SC passes signed values forward but uses the derivative of the clamp. CS does the reverse. The crossed rules can give updates that do not descend the displayed loss. All four training rules were tested with both inference maps, each with its own temperature fitted on development only.

[Try the one-parameter counterexample](https://www.raulv.dev/KAM/jacobian-lab.html) · [Read the derivation and ten Lean theorems](proof/README.md)

On a strictly negative row the signed head returns the earlier mean plus a negative multiple of the difference between current and earlier values. Clamping drops that term. Its derivative no longer passes the direct effect of changing the current weight, but it still passes changes to the earlier mean. With the same incoming gradient we can compare these local rules exactly. In a trained network, the incoming gradient can itself change with the forward output.

## Design and limits

We reused the [1,024 World Bank abstracts](SOURCE.md) and 153,600 targets from the preceding study. This is a mechanism study on an opened panel. It supplies no independent replication. Each of 192 models trained for 2,048 updates with 9,830,400 next-token targets. Every cell has six initializations crossed with four data orders. Each paper has equal weight.

The [registered tests](PLAN.md) resample starts, orders and papers together in 50,000 paired bootstrap draws and use two-sided Bonferroni adjustment across 20 comparisons. A positive finding needs a lower bound above zero, at least one millinat per token in mean effect, favorable means for every order and at least five starts. Reverse for negative effects. A joint finding requires five common favorable starts and the same direction across the relevant tests. Inconclusive comparisons do not establish equivalence.

The geometry probe uses positions 19, 59, 99 and 139 from each of eight fixed development windows. For each layer, center its 32 hidden vectors across positions and form the matrix of all pairwise inner products. Scale that matrix to unit Frobenius norm. Its inner product with the corresponding SS matrix is linear centered kernel alignment (CKA). The plotted quantity is one minus this similarity. It describes the relative arrangement of those probe vectors and is insensitive to orthogonal rotations and overall scaling. It does not identify causal features.

[Scores](scores.csv) · [Tests](tests.csv) · [Decisions](decision.log) · [Paired cells](cells.csv) · [Frozen interventions](interventions.csv) · [Geometry](geometry.csv) · [Trajectories](curve.csv) · [Audit](audit.log)

Only aggregate results and code are public. Full replay requires the private inputs and prior experiment receipts.

HPG jobs 55540070–55540077 used 7,895 summed L4 seconds. All 96 ordinary training records reproduced their archived arrays byte for byte, including the single-layer intervention records for 48 signed fits. The 96 crossed runs matched the corresponding initial states. Independent recomputation reproduced all 20 estimates and 40 confidence endpoints.
