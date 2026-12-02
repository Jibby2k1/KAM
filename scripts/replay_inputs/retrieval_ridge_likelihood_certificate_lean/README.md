# E449 · Ridge suboptimality and likelihood curvature

The certificate used by E446 comes from a lower supporting inequality in a real inner-product space. If the λ-strong lower support at `x` uses vector `g`, then every comparator `y` satisfies

\[
f(x)-f(y)\leq \frac{\lVert g\rVert^2}{2\lambda},\qquad \lambda>0.
\]

If `y` also admits the stationary strong support, the theorem gives `‖x−y‖ ≤ ‖g‖/λ`. The elementary quadratic `f(x)=λx²/2` attains both bounds. These guarantees require only the stated inequalities at the two points. Taking `y` to be a minimizing point yields the reported objective-gap certificate when that point exists.

The source also proves that adding a squared-norm ridge term to any convex lower tangent yields the λ-strong lower support, with vector `g+λx`. In a finite matrix space the inner product is Frobenius, so this yields exactly the gap expression used by the full-matrix solver. E446 estimates the gradient in finite arithmetic. The proof establishes the exact formula under the mathematical assumptions. The implementation’s numerical check uses independent per-query arithmetic and an explicit tolerance.

## Finite likelihood

For a nonempty finite candidate list and affine logits `a_i+t b_i`, let `Z(t)=Σᵢ exp(a_i+t b_i)` and `p_i(t)=exp(a_i+t b_i)/Z(t)`. The proof differentiates the finite sum and quotient against Mathlib’s real calculus and establishes

\[
\frac{d^2}{dt^2}\log Z(t) = \sum_i p_i(t)\left(b_i-\sum_j p_j(t)b_j\right)^2 \geq 0.
\]

The fixed mean-positive term is affine on this line. Subtracting it preserves the curvature. Convexity and the tangent inequality follow. A finite average of these list objectives keeps that lower tangent. For the fixed bilinear-score problem, each logit is affine in the coefficients of the full matrix. This explains the distinction between a full real matrix and its nonlinear factored parameterization. The guarantee concerns the ridge training objective. It does not give a held-out ranking interval or a guarantee about a factored optimizer.

The finite-sum component generalizes the diagonal variance identity to two directions. It verifies the centered product equals the raw mixed moment minus the product of means. It proves nonnegativity on the diagonal. Individual off-diagonal covariances can have either sign. The previous `ConditionalRouteFisher.lean` and `FisherEvenOdd.lean` cover fixed categorical quadratic and finite endpoint identities. This package adds the actual log-partition and mean-positive differentiability and its connection to the ridge certificate.

## Reproduce

Use Lean 4.23.0 and built Mathlib at commit `37df177aaa770670452312393d4e84aaad56e7b6`, with its pinned package builds available, and Python 3.11 or later. The audit checks every exported theorem with warnings treated as errors and permits only standard Lean axiom dependencies. The rational fixture independently checks scalar sharpness, two-dimensional positive ridge quadratics, normalized covariance, and Taylor coefficients of the differentiated partition quotient.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```
