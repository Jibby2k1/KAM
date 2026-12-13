# What does matching the training order measure?

Fix one initialization and four data orders. For each order compare an early pattern of attention across three heads with its own final pattern and the three other final patterns. **The difference in average squared distances measures how far the early differences between orders project onto the final ones.** Both direction and size matter.

## Four orders

For scalar readings x and y, there are four matched products, twelve ordered mismatches and six unordered pairs. Write covariance with divisor four. Lean verifies

$$
 G(x,y)=\frac14\sum_i x_i y_i-\frac1{12}\sum_{i\ne j}x_i y_j
 =\frac1{12}\sum_{i<j}(x_i-x_j)(y_i-y_j)
 =\frac43\operatorname{Cov}(x,y).
$$

To see the factor, expand the six differences. Each matched product occurs three times. Each mismatched product occurs once with a minus sign. The total is also four times the sum of centered products. With x=y, G equals the sum of squared deviations from the order mean divided by three. It vanishes exactly when all four values agree. These equalities need no distributional assumptions.

## Three heads

First subtract the mean **across heads within each order**. Call this operation C. For a three-head pattern a define u(a)=a₀−a₁ and v(a)=a₀+a₁−2a₂. Their coefficient vectors (1,−1,0) and (1,1,−2) are orthogonal, each perpendicular to the common shift (1,1,1). Their squared lengths are two and six. Consequently

$$
 Ca\cdot Cb = u(a)u(b)/2 + v(a)v(b)/6.
$$

Dividing u and v by the square roots of two and six gives orthonormal coordinates. Every centered squared length and dot product survives this two-dimensional display. The discarded mean must be reported separately.

## The measured distance gap

For paired three-head readings xᵢ and yᵢ let Δ be mean squared distance between different orders minus mean squared distance within the same order, using centered heads. In the expansion of squared distance, both squared lengths have identical weights on both sides. Only twice the matched dot-product advantage remains.

Now subtract the mean **across the four orders for each coordinate**. Stack the resulting orthonormal coordinates in X for the checkpoint and Y for the final step. The identities above give

$$
 \Delta(x,y)=2\left(G(u(x),u(y))/2+G(v(x),v(y))/6\right)
 =\frac23\langle X,Y\rangle .
$$

Thus the protocol's normalized gap is ⟨X,Y⟩/‖Y‖² whenever Y has positive squared length. If X is also nonzero this is cosine similarity times ‖X‖/‖Y‖. At common initialization Δ is zero. The normalized gap ends at one by construction. For X=Y/4 the direction is already exact but the score is only 0.25. For X=2Y it reaches two. An opposite direction gives a negative value. Omit ratios with zero denominator. For pooled results sum the numerators and denominators within starts before dividing, keeping head identities local to each start.

This is a deterministic identity. It provides no evidence by itself that order effects are reproducible, that a particular head causes a prediction, or that one scorer generalizes better. The four orders and twelve mismatches reuse the same trajectories.

## Verification

[OrderPlane.lean](OrderPlane.lean) formalizes the finite sums, covariance and variance identities, centered geometry, squared distances and normalized projection. [audit.log](audit.log) records 19 theorem checks with only propext, Classical.choice and Quot.sound. Run `sh proof.sh` with Lean and Mathlib 4.23.0 available to repeat with warnings treated as errors.
