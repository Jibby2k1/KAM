# E702 Local write attainability with fixed keys and values

For a finite nonempty bank with positive base weights \(b_i\), the fixed-key write is
\[
g(\theta)=\sum_i p_i(\theta)v_i,\qquad
p_i(\theta)=\frac{b_i\exp\langle k_i,\theta\rangle}{\sum_j b_j\exp\langle k_j,\theta\rangle}.
\]
The Lean proof differentiates the normalized probabilities and their vector write. Its Fréchet derivative is the covariance of values with the key score in each query direction. The derivative of this covariance along a second query direction is the third centered moment of the value and the two scalar scores.

Suppose \(J=Dg(\theta_0)\) has a supplied bounded linear right inverse \(R\) in the chosen write coordinates. For \(F(z)=g(\theta_0+Rz)-g(\theta_0)\), the centered third-moment bound gives a global Lipschitz bound \(D_VD_K^2\lVert R\rVert^2\) on \(DF\). Here \(D_V,D_K\) bound the pairwise value and key diameters. The radial integral gives
\[
\lVert F(z)-z\rVert\le (L/2)\lVert z\rVert^2
\]
for any positive \(L\) at least that bound. On the ball of radius \(1/(2L)\), \(z\mapsto u-(F(z)-z)\) is \(1/2\)-contracting and maps the ball into itself when \(\lVert u\rVert\le 3/(8L)\). The constructive proof starts at zero, uses a geometric bound to obtain a Cauchy sequence and proves there is a unique solution in that chart and ball. Outside the chart a query can share the same write.

## Two exact limits

With the four fixed scalar keys \((-2,-1,1,2)\), uniform base, and \(x=e^\theta\), both examples have derivative zero at \(\theta=0\).

| Values | Exact write | Consequence |
| --- | --- | --- |
| \((-1,2,-2,1)\) | \((x-1)^3/(x^3+1)\) | Every query neighborhood of zero attains a two-sided write interval. |
| \((1,-1,-1,1)\) | \((x-1)^2(x^2+x+1)/(1+x+x^3+x^4)\) | All writes are nonnegative, with equality only at zero. |

Differentiating any differentiable local query recovery gives a right inverse of the write derivative. The first scalar example therefore permits local write coverage while its rank-zero tangent obstructs differentiable recovery. The second has a global directional obstruction. These conclusions concern the actual weighted-sum write with frozen keys and values. A trained query restriction, finite-precision execution, or a downstream response needs separate evidence.

The independent rational replay checks 256 finite third-moment banks, 144 positive rational exponents and 2,500 quadratic-ball pairs. A scalar quadratic reaches the negative registered target boundary exactly. That is a control for the abstract contraction certificate.

## Replay

Run with Lean v4.23.0, built Mathlib v4.23.0 and Python 3.11 or later.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The replay authenticates the inherited E694 source, compiles 34 E702 theorems with warnings as errors and reproduces the axiom and exact-rational fixture reports.
