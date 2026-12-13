# What survives a balanced sign change?

The control flips the signs of 32 out of 64 rows within each attention head. It keeps the size and singular values of the proposed change fixed while testing how the direction of each row matters to the model.

## A two-logit example

Let a weight change be a single column with entries $(1,1)$. Give a linear reader a unit input. At a midpoint with equal probabilities, the two logits change by the same amount. The odds stay fixed. Flip one row and the logit change becomes $(1,-1)$. The odds now change, although the squared column length is still two.

More precisely, the half variance of a two-logit change $(a,b)$ under equal probabilities is $(a-b)^2/8$. It goes from zero to one half in this example. The reverse sign change would reduce sensitivity. There is no universal direction to the effect.

The same invariant holds in any dimension. Write $A$ for the matrix of weight differences and $Q$ for the diagonal sign matrix. Since each squared sign is one, $(QA)^T(QA)=A^TA$. The proof checks equality of all column inner products. The singular values then agree by their definition as square roots of the eigenvalues of this common Gram matrix. Rescaling each control separately to match Fisher cost can change its singular values. The invariant applies before that rescaling.

## Why the control has a small negative correlation

Fix one row $i$. Under a uniform permutation of any fixed balanced sign vector, the sign product $s_i s_j$ has the same expectation $c$ for all other rows $j$ in the head. The sum of the signs is always zero. Multiply that sum by $s_i$ and average over permutations.

$$0 = 1 + 63c,\qquad c = -1/63.$$

Equivalently, among the 63 remaining rows, 31 agree with the first sign and 32 disagree. Each sign has mean zero. Products from independently permuted heads have mean zero as well.

## What happens to the Fisher quadratic?

At a fixed midpoint, let $r_i$ be the logit response to the change in row $i$ under the linearized model. Let $p$ be the midpoint probabilities. Write $B_{ij}=\tfrac12\operatorname{Cov}_p(r_i,r_j)$. The half variance of the total response is $\sum_{ij}B_{ij}$. After changing row signs it becomes $\sum_{ij}s_i s_j B_{ij}$. Thus within a single head the exact permutation average is

$$
\mathbb E_s\!\left[\sum_{ij}s_i s_j B_{ij}\right]
= \frac{64\sum_i B_{ii}-\sum_{ij} B_{ij}}{63}.
$$

The diagonal stays intact. The off-diagonal terms within a head receive weight $-1/63$, and independent heads lose their cross terms in expectation. For example, if all 64 row responses are identical, the balanced control cancels them exactly. Any coherent update of that form would appear sensitive relative to the control. A comparison with ordinary dot attention is needed to ask whether the effect is specific to radial attention.

## Scope

[RowSigns.lean](RowSigns.lean) verifies the Gram identity, binary counterexample, finite permutation expectations and within-head quadratic formula for arbitrary real coefficients. The [axiom audit](audit.log) reports only propext, Classical.choice and Quot.sound across twelve results. In a matching Lean and Mathlib 4.23.0 project, run `lake env lean -DwarningAsError=true RowSigns.lean`.

The proof uses an exact uniform average over permutations. Four sampled sign patterns estimate that average. The quadratic interpretation assumes fixed linear responses and one midpoint. Neither finite nonlinear model changes nor the exact KL of the sampled controls are governed by this formula without further assumptions. The proof does not certify a random number generator or any gain in predictive accuracy.
