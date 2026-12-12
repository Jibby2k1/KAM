# Which part of the update is random?

One logit corresponds to token i. Denote its softmax probability by p and its conditional probability among tokens sharing its first byte by q. For a target byte sampled independently from the fit histogram, let s be the probability of drawing that first byte.

Differentiating minus the log of the total probability of the target group gives p − q when the sampled byte matches, and p otherwise. The expected gradient is p − sq. This is exactly the derivative of cross-entropy against the histogram. Its variance is s(1 − s)q². Sum over tokens for the covariance trace. This trace is computed before the auxiliary weight and batch average. Token components share randomness. They are not independent.

For a fixed prediction residual a, step size η and any fixed linear projection U of a gradient, with m its mean, the squared residual obeys

    E[(a − ηU)²] = (a − ηm)² + η² E[(U − m)²].

[Four checked statements](Noise.lean) cover the scalar expectation, scalar variance, projected identity and nonnegativity. [Lean audit](Noise.audit) · [Independent differentiation test](check.py).

The projection can include a fixed Jacobian or fixed preconditioner. Adam updates its denominator using the realized gradient, so the identity alone gives no comparison of trained models. A roll within a minibatch also has a different dependence structure from independent sampling. The IID arm isolates sampling from a known histogram. The two different ways of applying it can diverge after even one step.

## What calibration tests

For inverse temperature b, fixed logits z and observed token y, loss is log sum exp(bz) minus b times z_y. Its first derivative is the tilted mean minus z_y and its second derivative is the tilted variance. We apply five constrained Newton steps starting at 1 on separate calibration groups. This rescales confidence without changing rankings. If a gain disappears, the conditional comparison says a scalar was sufficient to match the score under this protocol. It does not identify the cause of the weight change.
