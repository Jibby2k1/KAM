# Perfect rankings can have worse log loss

**One model can rank all three inputs correctly. Another cannot, yet a single setting of the second model has lower log loss than every setting of the first.** The proof applies to two specified families on three synthetic inputs. It explains why we stopped this product variant before natural text evaluation.

[Try the confidence sliders](https://www.raulv.dev/KAM/results.html#ranking-loss) · [Lean proof](Access.lean) · [Axiom audit](Access.audit) · [Training code](fit.py)

![Correct-key probabilities and loss during training](access.png)

## The smallest example

Choose between keys 1 and 0. Their score difference is the gap. Key 1 wins for a positive gap. We require strict inequalities. On inputs −1, 0, 1 the desired keys are 1, 0, 1. Their frequencies are ¼, ½, ¼. The signed margin is the gap multiplied by the desired sign. Log loss for margin m is log(1 + exp(−m)).

Let q(x) = a + bx, z(x) = c + dx and h(u) = u / [4(1 + |u|)]. Consider two ways of modifying q.

| Model | Gap | What changes |
|---|---|---|
| Bounded product | q(x) − h(x z(x)) | A bounded offset can change the winner. |
| Temperature | q(x) [1 + 2h(z(x))] | A positive multiplier preserves the winner and changes confidence. |

Choose q = −1/16 and z = −x in the product. The gaps are +1/16, −1/16, +1/16. Every correct key gets about 51.56% probability. The temperature model cannot give this pattern. An affine function positive at both endpoints is positive at their midpoint.

Now give the temperature model q(x) = 0.7 log(3)(2x−1) and z(x) = 11 + 30x. Its correct-key probabilities are about 23%, 75% and 76%. It misses the left input. Its weighted loss is **0.57809 nats**. This is an explicit example, independent of training.

## Why the product can never catch up in loss

1. The weighted mean of signed affine gaps is zero because (a−b) − 2a + (a+b) = 0.
2. The product offset vanishes in the middle. Its magnitude at the endpoints is below ¼. The endpoints together have half the probability mass, so the mean margin cannot exceed ⅛.
3. Logistic loss is convex and decreasing. Averaging losses therefore gives at least the loss of the average margin, which is at least **log(1 + exp(−⅛)) ≈ 0.63260 nats**.

The bound is sharp. Set z(x) = −vx for positive v and q = h(−v)/2. All three margins are v/[8(1+v)]. They approach ⅛ as v increases. Continuity gives the loss limit. This bound relies on the offset vanishing at zero. It does not apply to the centered variant below.

[Lean](Access.lean) verifies strict sign feasibility and impossibility, a midpoint inequality, the lower bound, attainable margins arbitrarily close to ⅛ and the strict loss comparison using exact inequalities. The strict comparison uses the weaker sufficient lower bound log 2 − 1/16. The decimal values are numerical illustrations. The continuity argument is given above. All 16 audited statements use only standard axioms. Neither model family dominates both metrics on this task.

[The exact temperature limit](ENTROPY.md) is 0.562335 nats. The derivation gives a general entropy bound for bounded positive score multipliers.

## How learning changes the picture

We used Adam with step size 0.02 and 1,024 updates on the same three inputs, with four parameters, zero initial gate and the same random query within each pair. The table uses batches of 32 sampled from the specified distribution. We evaluated the exact population after training. Each success requires all three rankings to be strict and correct. There are no unseen examples.

| Variant | Successful fits out of 64 | Mean loss in nats |
|---|---:|---:|
| Conditional offset h(z) | 41 | 0.64981 |
| Bounded product | 48 | 0.64188 |
| Temperature | 0 | 0.59328 |
| Product with shuffled multiplier | 0 | 0.69429 |
| Centered product | 63 | 0.59287 |
| Cubic parameterization of centered product | 0 | 0.69386 |

The shuffled control permutes the multiplier among examples in each batch. We score it over independent multipliers, requiring correct predictions for every input and multiplier. With one noisy batch in 16 and the other batches balanced, the product won all 64 fits but still incurred 0.64131 versus 0.59446 for temperature. With a completely symmetric start the conditional offset went from zero successes under balanced batches to 64 with occasional noise. The exact cancellation in that model is fragile.

The main product needed ≥48 successes and mean loss at least 0.005 nats below each of the conditional, temperature and shuffled controls in both noisy regimes. **Failed against temperature.** The subsequent proof explains why this particular control can defeat the entire family in loss. We kept the original decision.

## Same functions, different gradients

The centered offset is h(c(2x²−1)+dx). Replace c with c³ to obtain the cubic variant. Both can represent exactly the same functions since real cubing is onto. At c = 0 the derivative through c³ vanishes on every example. The linear d term alone cannot change the middle score, and its endpoint offsets are opposite. With zero initial c, the cubic model stays unable to fit all signs, even under noisy batches. This singular parameterization is a deliberately constructed control.

At an initially tied forecast the ordinary conditional and centered offsets have the same weighted Gram matrix of gate derivatives. Their derivatives point in different directions across examples. The centered feature aligns with the desired signs. Its initial loss derivative with respect to c is ⅛, compared with zero for the conditional offset. The training script checks these identities numerically. The [earlier proof](Conditional.lean) checks the affine residual cancellation and a quadratic residual identity on this fixture.

The centered control cleared the separate 48-win and 0.005-nat advantage requirements over cubic. The 0.00041 difference between centered and temperature is exploratory. Changing the feature also changes the attainable margins. This experiment supplies no generalization or pretraining advantage.

## Reproduce

Run `python fit.py`, `python analyze.py` and `python figure.py` in this directory with PyTorch, NumPy and Matplotlib. [Recorded checkpoints](scores.json) include all starts and all batch schedules. Run `node test.cjs` for a simulated DOM check. Compile each Lean file with Lean and Mathlib 4.23.0 and warnings as errors. The neural optimization and the course demonstration are outside the Lean proof.
