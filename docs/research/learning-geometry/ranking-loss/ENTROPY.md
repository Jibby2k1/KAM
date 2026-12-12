# How much can a temperature help without changing the winner?

**The exact best limiting loss on the three inputs is H(¼) = 0.562335 nats for the temperature family.** The product family approaches 0.632599. Even perfect optimization of the bounded product cannot beat the best temperature in log loss on this fixture, though it can achieve perfect ranking. This result adds a sharp bound to the [published comparison](https://github.com/Jibby2k1/KAM/tree/d86e9ff4/docs/research/learning-geometry/ranking-loss).

![Limits and measured loss](entropy.png)

## The identity behind the bound

Write ℓ(u) = log(1 + exp(−u)) for logistic loss of a signed margin u. The binary entropy H(p) is −p log p − (1−p) log(1−p). For any 0 < p < 1,

    ℓ(u) ≥ H(p) − p u.

The slack is the binary KL divergence from probability p to the predicted error probability 1/(1+exp(u)). This is the tangent lower bound on log loss, with equality when the two probabilities agree.

Suppose a model can multiply its signed margins by factors between L and R, with 0 < L ≤ R. Set p = L/(L+R). For nonnegative margins apply the inequality with p and use the upper scale R. For negative margins apply it with 1−p and use the lower scale L. The two slopes agree because pR = (1−p)L. Thus for any permitted multiplier s,

    ℓ(su) ≥ H(L/(L+R)) − [LR/(L+R)] u.

Averaging under any probability weights preserves the inequality. For zero mean signed margin, the floor depends only on the ratio of the scales. In the three-input problem the weighted signed affine margin is identically zero, regardless of its coefficients. Here L = ½ and R = 3/2. This gives the floor H(¼). The entropy here comes from the ratio of allowed scales. The labels themselves are deterministic given the inputs.

## Why this bound is sharp here

Let the affine query be (2 log 3 / 3)(2x−1), let z = v(1+2x) and scale by 1 + z/(2(1+|z|)). As v grows, the left multiplier approaches ½ and the other two approach 3/2. The resulting signed margins approach −log 3, log 3 and log 3. The model assigns the correct class probability ¼ on the left and ¾ elsewhere. The left example has mass ¼, giving exactly H(¼) in the limit. For every positive tolerance ε the explicit choice v = log(3)/ε comes within ε. This is an infimum, with no claim that a finite parameter achieves it.

[Lean and Mathlib 4.23.0](Entropy.lean) checked 11 statements with warnings as errors. The [audit](Entropy.audit) lists only standard axioms. The finite weighted inequality is formalized in normalized multiplier coordinates. The arbitrary interval inequality is pointwise. The three-point result includes the lower bound and constructive ε approximation. The KL interpretation and experimental summaries are separate.

## Separating approximation and optimization

With random batches and matched random query starts, the temperature won on log loss in all 64 paired streams. Its average loss was 0.030947 above its floor. The bounded product came closer to its own floor, finishing just 0.009279 above it. Their mean loss difference therefore decomposes as

    0.048596 = 0.070264 + 0.009279 − 0.030947.

The attainable-function gap is larger than the measured one. Incomplete fitting narrowed the observed gap. No claim about independent data, other parameterizations or full networks follows. Rebuild the figure and numbers via [decompose.py](decompose.py) in this directory. [Numerical output](results.log).
