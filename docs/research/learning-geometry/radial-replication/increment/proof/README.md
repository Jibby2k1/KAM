# How much can changing a mixture weight explain?

Fix one prefix. Let $C$ and $D$ be strictly positive probability vectors on a finite vocabulary. Every mixture of these predictions lies on the segment $C+s(D-C)$ for $0\le s\le 1$. For a candidate distribution $P$, find the closest prediction on this segment. We measure distances by freezing the categorical Fisher metric at a positive reference distribution $B$.

$$
\langle u,w\rangle_B=\sum_i \frac{u_i w_i}{B_i},
\qquad \|u\|_B^2=\langle u,u\rangle_B.
$$

This is a fixed quadratic metric. Global Fisher–Rao geodesic distance and KL divergence describe different minimization problems.

## The closest mixture

Put $v=D-C$. For distinct endpoints, the solution is

$$
t=\max\left(0,\min\left(1,\frac{\langle P-C,v\rangle_B}{\|v\|_B^2}\right)\right),
\qquad Q=C+t v.
$$

The residual has inner product $r=\langle P-Q,v\rangle_B=\langle P-C,v\rangle_B-t\|v\|_B^2$. Clipping gives three cases.

| Weight | Residual condition |
|---|---|
| $t=0$ | $r\le 0$ |
| $0<t<1$ | $r=0$ |
| $t=1$ | $r\ge 0$ |

Thus $(s-t)r\le 0$ for every feasible weight $s$. For $Y=C+s v$, expanding the squared error gives

$$
\|P-Y\|_B^2
= \|P-Q\|_B^2+\|Q-Y\|_B^2-2(s-t)r
\ge \|P-Q\|_B^2+\|Q-Y\|_B^2.
$$

Equality holds for every $Y$ when $t$ is interior. Every $Y\ne Q$ has strictly larger error. The weight is also unique if $C\ne D$. For identical endpoints all weights yield the same prediction. Lean's real division by zero returns zero, selecting $t=0$ in this case. Numerical implementations should handle this case explicitly.

## What this verifies

[Projection.lean](Projection.lean) checks the identities and inequalities in exact real arithmetic. It proves that $Q$ is positive and normalized, that projecting twice gives the same result, and that adding the residual to $Q$ restores $P$. If the candidate already lies on the segment, projection leaves it unchanged.

The theorem `log_saving` verifies the pointwise accounting for any observed target $y$ with positive probabilities.

$$
\log\frac{P_y}{B_y}-\log\frac{Q_y}{B_y}=\log\frac{P_y}{Q_y}.
$$

The chosen weight minimizes squared distance over the vocabulary. The log saving at a particular target can have either sign. The proof gives no empirical performance guarantee, causal interpretation, or floating-point error bound.

With Lean and Mathlib 4.23.0, run `lake env lean -DwarningAsError=true Projection.lean`. The [axiom audit](audit.log) covers all 23 theorems.
