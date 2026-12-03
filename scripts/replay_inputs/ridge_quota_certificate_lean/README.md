# E561 spectral certificate for quota-constrained ridge reduction

Let $K$ be the finite symmetric candidate Gram matrix after common anchors and $B$ the target-by-candidate cross matrix after those same anchors. For a mean across $m$ equally weighted targets, scale each target row of $B$ by $1/\sqrt m$. More generally, multiplying each row by the square root of its nonnegative target weight represents a weighted sum. Fix the same $K$, $B$, ridge $\lambda$, and stratum quotas across all comparisons.

For any selected candidate set $S$, define

$$
G(S)=\operatorname{tr}\left[B_S(K_S+\lambda I)^{-1}B_S^{\mathsf T}\right],
\qquad q_i=\sum_t B_{ti}^{\,2}.
$$

Here $K_S$ is a principal block and $B_S$ restricts the columns. The empty selection has zero gain.

## Spectral and quota certificates

Suppose the *full pool* has certified quadratic-form bounds $\ell I\preceq K\preceq LI$, with $\lambda+\ell>0$ and $\lambda+L>0$. Extending any selected vector by zeros preserves its Euclidean squared norm and quadratic value, so the same bounds hold on every principal block. Then

$$
\frac{\sum_{i\in S}q_i}{\lambda+L}
\ \le\ G(S)\ \le\
\frac{\sum_{i\in S}q_i}{\lambda+\ell}.
$$

The proof uses $b^{\mathsf T}H^{-1}b=\max_x(2b^{\mathsf T}x-x^{\mathsf T}Hx)$ for $H=K_S+\lambda I$. Completing the square proves this identity for the exact inverse. Evaluating the expression at $x=b/(\lambda+L)$ gives the lower bound. Replacing its quadratic penalty by $(\lambda+\ell)\|x\|^2$ gives the upper bound after completing the scalar-ridge square. Lean derives invertibility from the positive lower bound and reassembles the trace as a finite sum of the row quadratic forms. It does not compute the spectral enclosure.

For each stratum choose its quota of entries with greatest $q_i$, with any deterministic tie rule. The membership, count, and pairwise score conditions form a finite check of this selection. Let $M$ be the sum of these energies. The corresponding quota-feasible set has gain at least $M/(\lambda+L)$, and every quota-feasible set has gain at most $M/(\lambda+\ell)$. A zero-extension variational argument also gives $G(S)\le G(\mathrm{pool})$ even when the pool itself violates quotas. Therefore the two upper bounds may be intersected:

$$
 \frac{M}{\lambda+L}\ \le\ \max_{S\text{ quota-feasible}}G(S)\
 \le\ U=\min\left\{G(\mathrm{pool}),\frac{M}{\lambda+\ell}\right\}.
$$

For a fixed baseline roster $S_0$, any requested gain $\tau$ is infeasible if $U-G(S_0)<\tau$. Equality does not certify infeasibility for a weak at-least-$\tau$ requirement. A baseline lower enclosure and upper-certified $U$ suffice if the calculation is numerical. For PSD Gram matrices $\ell=0$ is valid, though it can give a loose upper bound. A narrower enclosure must be independently certified.

## Sharpness and scope

A diagonal Gram with eigenvalues 1 and 4 and ridge 1 attains either endpoint when the target cross row lies on the corresponding eigenvector. The exact case $K=\mathbf{1}\mathbf{1}^{\mathsf T}$ on $k$ candidates and $B=b\,\mathbf{1}^{\mathsf T}$ has gain $kb^2/(\lambda+k)$. With the valid lower bound $\ell=0$, the separable upper bound is $kb^2/\lambda$, which can overstate achievable gain by the factor $1+k/\lambda$ for nonzero $b$. The six-candidate fixture at ridge $1/16$ attains gain $96/97$ with separable upper bound $96$.

Energy ordering need not optimize the selected gain. In a two-stratum fixture, selecting the largest energies chooses two duplicate directions and gives $2/3$. Choosing a weaker but orthogonal row instead gives $25/32$ under the same quotas. Neither example depends on response labels or ranking accuracy.

The earlier BridgeInformation package verifies one-row Sherman–Morrison updates and separates determinant gain from held-direction reduction. E561 adds a simultaneous finite-set ceiling under exact quotas. Its exchange argument uses the same cardinality principle as UniformReadDrift, applied separately to supplied top-energy sets in each stratum. The E545 reference target moment can certify a ceiling for reference gain. To certify anything about E545's separate audit target, its own cross matrix and baseline must be used in an authorized read-only role. The observed E545 greedy-versus-hash audit improvement by itself does not establish a global upper bound. This package uses generated data only and reports no E545 feasibility decision.

## Replay

- [RidgeQuotaSpectral.lean](RidgeQuotaSpectral.lean) checks principal restriction, inverse and trace inequalities, full-pool monotonicity, and the diagonal and duplicate calculations.
- [RidgeQuotaSelection.lean](RidgeQuotaSelection.lean) checks quota feasibility, exact modular mass optimality, and the threshold implication.
- [fixture_e561.py](fixture_e561.py) enumerates all quota-feasible rosters in 96 generated configurations using exact rational solves. It independently compares primal and dual gains at the top-energy and full-pool rosters. The [fixture receipt](exact-fixture.json) also records exact sharpness and redundancy cases.
- [lean-audit.txt](lean-audit.txt) records the axiom dependencies of each public theorem.

Use Lean 4.23.0 and built Mathlib at commit 37df177aaa770670452312393d4e84aaad56e7b6.

    ./check.sh /path/to/mathlib /path/to/lean/bin/lean python3
