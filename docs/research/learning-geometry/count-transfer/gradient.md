# A fixed count mixture changes how strongly each example teaches

For a single eligible target, let p be its positive conditional probability under the trainable model and c its nonnegative conditional probability from frozen counts. Both condition on the same eligible set. Let t be any one-dimensional differentiable path through model parameters, holding the prefix, eligible set and count probabilities fixed.

The one-eighth mixture has probability (7p + c)/8. Its log derivative is

    d log((7p + c)/8) / dt = 7p′ / (7p + c)
                             = [7p / (7p + c)] · d log p / dt.

The same multiplier applies after negation for conditional negative log loss. It measures what fraction of the mixed target probability came from the trainable model. The mixture weight is fixed, but this fraction varies by target and by training step.

| Count probability relative to p | Fraction of conditional derivative retained |
|---|---:|
| 0 | 100% |
| 1 | 87.5% |
| 7 | 50% |
| 63 | 10% |

The coefficient lies in (0,1], equals one only at c = 0, and decreases strictly as c increases at fixed p. It is at most one half exactly when c ≥ 7p. When counts already predict a target much more strongly, the mixture reduces its conditional learning signal. This is a statement about a single target. Unequal weights can rotate the summed gradient over a batch. An adaptive optimizer can change the update further.

## The protected score has another term

Let m be the model’s total probability mass on the eligible set. The protected full probability for an eligible target is m(7p+c)/8. Its log derivative is

    m′/m + [7p/(7p+c)] · p′/p.

Protection preserves the model’s m at a fixed parameter value. It does not make m constant across training. Only the conditional part is rescaled. A familiar target outside the eligible set keeps the original score and derivative when protection is implemented exactly.

## Verification and scope

[Gradient.lean](Gradient.lean) proves twelve results including the logarithm derivative by squeezing secant slopes, the chain rule application, the coefficient thresholds and the protected derivative identity. No restriction on the sign of p′ is needed. At the differentiation point the required probabilities p and m are strictly positive. The count probability is constant along the parameter path. A learned count law, changing eligibility, or variable mixture coefficient requires additional derivative terms. These equations do not establish empirical learning gains, convergence or floating-point accuracy.

Run `sh gradient.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [audit](gradient.log) verifies each declaration in order with warnings treated as errors and standard axioms propext, Classical.choice and Quot.sound only.
