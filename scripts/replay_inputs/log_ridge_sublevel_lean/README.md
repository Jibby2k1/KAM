# Quantitative convexity on a half-product sublevel

Use E537's sign-gauged rank-one objective \(F\) on log magnitudes \(z_i\), with \(x_i=\exp z_i\). Each edge has nonnegative weight and a half-squared residual \((x_i x_j-1)^2/2\). Each vertex has ridge term \(\lambda_i x_i^2/2\), with a common supplied lower bound \(\lambda_i\ge\kappa>0\). Let \(D\) impose \(x_i x_j\ge1/2\) on every observed edge, and set \(S_B=D\cap\{F\le B\}\) for \(B>0\).

## Compactness and objective-gap certificate

Assume every vertex belongs to an observed edge. The nonnegative terms give \(x_i^2\le2B/\kappa\) for all vertices. For an incident edge \((i,j)\), \(x_i^2x_j^2\ge1/4\) gives \(x_i^2\ge\kappa/(8B)\). Lean checks the corresponding log-coordinate box and verifies that \(S_B\) is closed, compact and convex.

On this sublevel every ridge term has second derivative at least \(\mu=\kappa^2/(4B)\), and E537's edge curvature is nonnegative. Lean subtracts the quadratic \(\mu z_i^2/2\) from each vertex term and checks the finite strong-convexity inequality

\[
F((1-t)z+t y) + \frac{\mu}{2}t(1-t)\sum_i(z_i-y_i)^2
\le (1-t)F(z)+tF(y),
\qquad 0\le t\le 1.
\]

It also checks \(F(y)-F(z_*)\ge(\mu/2)\sum_i(y_i-z_{*,i})^2\) for any minimizer \(z_*\) in \(S_B\). This bound uses Euclidean distance between log coordinates and holds at feasible boundary minima. Its constant is a conservative lower bound. Graph connectivity is unnecessary. If a vertex has no constrained edge, its log factor can diverge to minus infinity while its ridge term tends to zero.

For the E524 normalization, \(\kappa=1/2048\) and \(B=1/128\) give \(\mu=1/131072\). The E531 optimum \(255/32768\) belongs to the sublevel in the sign-consistent gauge. On that sublevel a gap of at most \(10^{-6}\) bounds log-coordinate Euclidean distance to the optimum by \(0.512\).

## Why ordinary loss descent does not certify membership

The checked witness uses one observed edge with weight one, ridge \(1/8\) on both vertices, and positive factors \(2\) and \(1/4\). The initial product is exactly \(1/2\). The exact log gradient is \((1/4,-31/128)\). Every positive simultaneous plain-gradient step reduces the sum of the logs by \(\eta/128\), leaving \(D\). The loss derivative along this step is \(-1985/16384\) at \(\eta=0\), and Lean proves that sufficiently small positive steps strictly decrease the objective while leaving \(D\).

The sublevel result describes objective geometry at states that meet both constraints. The example concerns an unconstrained step in log coordinates. It supplies no optimizer-specific inference about the historical Adam path. Rate statements would need separate iterate feasibility and smoothness and step-size hypotheses.

## Replay

The two E537 source modules are bundled byte for byte from the sealed E537 stage. Twenty-four new Lean 4.23.0 theorems compile with warnings-as-errors and use only standard axioms. Independent generated fixtures verify 2,048 exact rational endpoint and directional-curvature bounds, 1,024 high-precision strong Jensen comparisons, 256 regular objective-gap comparisons, and 128 genuine descent departures in the exact-witness family.

Use built Mathlib 4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.10 or later.

~~~sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
~~~
