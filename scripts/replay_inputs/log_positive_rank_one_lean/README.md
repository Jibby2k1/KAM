# E537 · Strict convexity in a positive rank-one chart

Take a coherent signed rank-one problem and gauge its observed labels to \(+1\). Write each positive factor as \(x_i=\exp z_i\). For each edge \(e=(i,j)\), let \(s=z_i+z_j\) and \(p=\exp s\). Its unweighted log-coordinate loss and curvature are

\[
F_e(s)=\tfrac12(\exp s-1)^2,\qquad F_e''(s)=p(2p-1).
\]

A vertex ridge term \(\tfrac12\lambda_i\exp(2z_i)\) has second derivative \(2\lambda_i\exp(2z_i)\). Lean checks both scalar derivatives exactly.

## Convex region and stationarity

The closed region \(D=\{z:z_i+z_j\ge-\log 2\text{ for all observed edges}\}\) is convex. Along any segment \(z+td\) in \(D\), an edge with weight \(w_{ij}\ge0\) contributes \(w_{ij}p(2p-1)(d_i+d_j)^2\) to the second derivative in \(t\). This term is nonnegative. Ridge contributes \(2\lambda_i\exp(2z_i)d_i^2\) at each vertex. With \(\lambda_i>0\) for every vertex, any nonconstant segment has positive total curvature.

The finite Lean proof establishes strict convexity directly by adding one-dimensional Jensen inequalities. The edge terms are convex and at least one vertex ridge term is strict when two full states differ. It also verifies strict convexity of every nonconstant feasible straight-line restriction, the global-minimum implication of nonnegative feasible directional derivatives, and uniqueness of any such point in \(D\). A zero ambient Fréchet derivative implies the required stationarity condition. These results include boundary points.

## Connection to the regular optimum and its limit

The log-coordinate objective is exactly the primal squared-ridge objective under \(x_i=\exp z_i\). For the regular graph with mean edge loss and common ridge, [E531's square completion](../regular_rank_one_ridge_lean/README.md) produces a uniform positive optimum \(\sqrt{1-\rho}\) in the gauged chart, with \(\rho=m\lambda/d\). Its log edge product is \(1-\rho\), so the optimum lies in \(D\) when \(0<\rho\le1/2\). E537 verifies this membership, exact primal correspondence and transfer to a unique feasible minimum given the primal attainment premise. For E524, \(\rho=1/128\), the optimum is \(255/32768\) and the uniform edge product is \(127/128\).

Small products can occur with every factor positive. A graph with one edge, two vertices and ridge \(1/8\) at each vertex has curvature \(-3/32\) along the ray \(z_i=z_j=s/2\) at \(s=\log(1/4)\). Lean checks this exact counterexample to global convexity in log coordinates. The theorem gives no claim that plain or adaptive updates enter the half-product region, remain there or converge.

## Reproducibility

The package contains 29 warning-free Lean 4.23.0 theorems checked with standard axioms. The independent fixture verifies the E524 normalization and exact counterexample, 1,024 generated feasible Jensen inequalities and 256 high-precision scalar second differences. All 171 exact half-product fixture edges are included. The package uses generated data only.

Use Lean 4.23.0 and built Mathlib 4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6, and Python 3.10 or later.

~~~sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
~~~
