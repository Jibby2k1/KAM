# E681 · The same initial logistic geometry can give opposite fitted rankings

Two finite ridge-logistic objectives have initial descent $(2,1)$ and the same initial Hessian. Their unique fitted second-coordinate margins have opposite strict signs. Subtracting each objective’s value at zero also matches its zero-order term. The held comparison is the same fixed affine readout $w\mapsto y$ in both regimes.

The boundary is stronger than the earlier exact quadratic reversal in E675 and E677. E674 bounds how a fitted point can depart from its radius-normalized initial descent. E667 and E670 isolate observed rival assignment and its initial logistic responsibility geometry. E681 keeps both local derivatives of the fitted comparison fixed across two genuinely nonlinear objectives and gives an exact counterexample.

## Why the complementary schedules share the nonlinear part

For negative log logistic likelihood $L(z)=\log(1+e^{-z})$, Lean checks $L(-z)-L(z)=z$ and that $L(z)+z/2$ is even. Thus any finite weighted bag of zero-anchor margin magnitudes, with a choice of orientation $s_i\in\{+1,-1\}$, has loss

$$
\sum_i w_iL(s_i z_i)
=\sum_i w_i[L(z_i)+z_i/2]-\tfrac12\sum_i w_i s_i z_i.
$$

Complementary schedules share the even nonlinear potential. For the matched two-query rectangle, $h+e,h-e$ and $-h+e,-h-e$ are reversed feature bags with a fixed swap. The exact summed loss difference is $2h$ on any fixed score coefficients. The identity assumes zero anchors and exact signed feature matching.

## Four-row construction

The common ridge is $(x^2+y^2)/2$. In the positive schedule, include logistic margins $x/4$ and $y/4$ with weights 16 and 8 respectively. Their complementary schedule flips the signs of both margins. In each regime include the same pair of anchor rows $+2\kappa(x+y)$ and $-2\kappa(x+y)$, each with weight $1/\kappa^2$. The normalized anchor contribution is $(2/\kappa^2)\log\cosh(\kappa(x+y))$. This matches exactly the difference from the original anchor’s value at zero.

Within each regime the complementary schedules have the same weighted unoriented feature bag. Between $\kappa=1$ and $\kappa=4$, the anchor rows and weights differ by design. Their two first derivatives at the origin cancel. Their second derivatives both contribute $2(1,1)(1,1)^\mathsf T$. Including the ridge and signal rows, the exact first and second derivatives in the positive schedule are

$$
-D=(-2,-1),\qquad H=\begin{bmatrix}13/4&2\\2&25/8\end{bmatrix}.
$$

Lean proves the Hessian claim for the directional derivative of each gradient coordinate along every ray. Reflection takes the positive schedule’s unique optimum to the negative schedule’s unique optimum.

## Why the sign changes

Let $q=(2/\kappa)\tanh(\kappa(x+y))$. At the fit the two equations are $x+2\tanh(x/8)+q=2$ and $y+\tanh(y/8)+q=1$. For $\kappa=1$, a nonnegative $y$ would imply $q\le1$. Monotonicity and $\tanh(2/3)>1/2$ then imply $x+y<2/3$. The independent bound $\tanh(1/12)<1/6$ gives $x+2\tanh(x/8)<1$. This contradicts the first equation. For $\kappa=4$, the anchor contribution is always below $1/2$. A nonpositive $y$ would make the second equation impossible.

The exact optimum exists by continuity on a sufficiently large compact ball and the coercive ridge bound outside it. To prove uniqueness, pair the difference of the two stationary equations with the parameter displacement. Each non-ridge term is nonnegative by monotonicity, and the ridge contributes the squared displacement. Both parameters must coincide.

The independent rational replay brackets the stationary systems with geometric remainders for exponential series and exact outward dyadic rounding. It verifies $y$ within $[-0.0937304176,-0.0937304175]$ for $\kappa=1$, and $[0.4444968995,0.4444968996]$ for $\kappa=4$. The exact sign proof uses only analytic comparisons. This construction is a finite identification limit for two coefficient directions and a fixed held comparison. It supplies no native or pretrained model result.

## Replay

Use Lean 4.23.0 and the Mathlib v4.23.0 build at commit `37df177aaa770670452312393d4e84aaad56e7b6`. The Python fixture needs only the Python 3.11 standard library.

    ./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11

The check verifies the source checksums, runs Lean with warnings as errors, audits each public theorem’s axiom dependencies, and reproduces the independent fixture byte for byte.
