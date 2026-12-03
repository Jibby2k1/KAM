# E698 Nested code-row decomposition

Let \(F(x,y,c)\) be a scalar response on the complete three-dose grid. \(X\) and \(Y\) are the two displayed-code rows that E686 wrote jointly as group A. \(C\) is the original five-row group B. All three coordinates index the issued host, represented midpoint and donor states. The original grid is \(G(a,c)=F(a,a,c)\).

For each fixed \(c\), let \(g_c(x,y)=F(x,y,c)\) and \(d(c)=\operatorname{diagGap}(g_c)\), the average of its aligned endpoint responses minus its center. The original marginal A is exactly

\[
A = \tfrac14d(0)+\tfrac12d(1/2)+\tfrac14d(1).
\]

This follows by writing the original A as the average of the gap conditional on the endpoint law of \(C\) and the gap conditional on the centered law of \(C\). In each slice, E679 gives

\[
d(c)=\tfrac14 K_{XY}(c)+M_X(c)+M_Y(c),
\]

where \(K_{XY}\) is the alternating four-corner contrast and \(M_X,M_Y\) are the symmetric marginal-centering terms. The full E686 gap equals the original outer endpoint coupling \(K_{(XY),C}/4\), the three pooled code-row terms, and the original marginal for \(C\). The same code-row terms can be computed from the single grid formed by pooling the three full \(C\) slices at the stated weights.

For each component \(u(c)\), define the symmetric \(C\) contrast \((u(0)+u(1)-2u(1/2))/4\) and the endpoint tilt \((u(1)-u(0))/2\). The pooled component and these two contrasts reconstruct the three conditional components. A change in \(K_{XY}(c)\) across two \(C\) levels is a three-way finite contrast on the observed coordinates. It vanishes on any sum of functions of pairs of coordinates.

## Exact limits

| Example | Code endpoint coupling | X centering | Y centering |
| --- | ---: | ---: | ---: |
| Sign example at \(C=1/2\) | \(+2\) | \(+3\) | \(-1\) |
| Same example pooled | \(-1\) | \(+3\) | \(-1\) |
| Diagonal-preserving perturbation pooled | \(+2\) | \(-1\) | \(-1\) |

The sign example keeps original marginal A equal to \(+1\). The perturbation leaves both the full original nine-point grid and the full midpoint slice unchanged. In general, off-diagonal changes can shift the pooled code coupling by any prescribed amount while preserving those observed responses. On each slice an arbitrary shift \(k\) of the coupling can be paired with \(-k/2+t\) and \(-k/2-t\) in the two centering terms without changing the tied responses.

The two centering allocations are symmetric over orders at their respective grouping levels. In the explicit law game that pays one only if all three rows or groups use their endpoint laws, nested centering assigns \((1/4,1/4,1/2)\) to \(X,Y,C\). Flat three-player Shapley assigns \(1/3\) to each player. The decomposition concerns the finite intervention grid and does not assign a path-specific share of the unedited model.

A physical follow-up can check that each diagonal response uses exactly the old joint-write state and that the three disjoint writes leave other slots fixed. Each \(C\) slice requires its six off-diagonal states to settle all three code terms. With three slices that adds 18 states to the original nine for a complete matched family. The grid identities hold for the actual represented midpoints. Smooth dose curvature, natural execution and precision agreement each require separate evidence.

## Replay

Run with Lean v4.23.0, built Mathlib v4.23.0 and Python 3.11 or later.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The replay authenticates the inherited E679 proof, checks 15 E698 theorems with warnings as errors and reproduces 512 independent exact rational cube-pair tests and the exact counterexamples.
