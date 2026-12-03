# E577 fractional ridge ceiling under quotas

Fix a finite pool of feature vectors $a_i$, target vectors $b_t$, and positive definite base precision $H_0$. A fractional design has $0\le x_i\le1$ and integer weight quota $\sum_{i\in g}x_i=q_g$ within each stratum $g$. Binary designs are included. Use

$$
H(x)=H_0+\sum_i x_i a_i a_i^\mathsf{T},\qquad
R(x)=\sum_t b_t^\mathsf{T}H(x)^{-1}b_t,\qquad
G(x)=R(0)-R(x).
$$

Every such precision is positive definite. Each gain and bound can be divided by the target count to express a mean. The exact results use fixed target vectors for all designs.

## Trial and tangent certificates

For any trial vectors $z_t$, set $p_i(z)=\sum_t(a_i^\mathsf{T} z_t)^2$. Let $M_q(p)$ sum the largest $q_g$ values of $p_i$ within each stratum. This is the maximum linear score over the **entire fractional quota polytope**, with an integral maximizer. A cutoff value in each stratum bounds the contribution of every weighted entry on either side. Ties affect neither the maximum nor the certificate.

The variational lower bound on residual yields the following common upper bound on $G(y)$ for all feasible $y$:

$$
C(z)=R(0)-\sum_t\big[2b_t^\mathsf{T} z_t-z_t^\mathsf{T} H_0 z_t\big]+M_q(p(z)).
$$

The core uses E561's checked variational square and finite quota attainment. Its new equality decomposes the upper-bound slack at any feasible $x$:

$$
C(z)-G(x)=
\sum_t\left\|z_t-H(x)^{-1}b_t\right\|_{H(x)}^2
+M_q(p(z))-\sum_i x_i p_i(z).
$$

Both terms are nonnegative. Arbitrary trials are therefore valid when the expression is evaluated exactly. For the exact solution $z_t=H(x)^{-1}b_t$, evaluating the same trial at $y$ gives

$$
G(y)\le G(x)+\sum_i(y_i-x_i)p_i(z).
$$

Taking the quota maximum gives $C(z)=G(x)+M_q(p(z))-\sum_i x_i p_i(z)$. Zero remaining slack certifies global fractional optimality. This argument neither assumes convergence nor establishes that a fractional optimum is integral.

## Candidate-Gram form for future diagnostics

One algebraic way to evaluate arbitrary trials avoids lifting tensor features. Set $K^*_{ij}=a_i^\mathsf{T}H_0^{-1}a_j$ and $B^*_{ti}=b_t^\mathsf{T}H_0^{-1}a_i$. For any candidate-by-target coefficient matrix $D$ with columns $d_t$, take

$$
z_t=H_0^{-1}b_t-\sum_i H_0^{-1}a_i\,d_{it}.
$$

Completing the base quadratic gives $R(0)-\operatorname{baseTrial}(z)=\sum_t d_t^\mathsf{T}K^*d_t$ and $a_i^\mathsf{T}z_t=B^*_{ti}-(K^*d_t)_i$. For the E569 conditional Gram convention with ridge $\lambda$ and unscaled cross rows $B$, use $H_0=\lambda I$ on whitened features and scale the target residual by $\lambda$. The same mean-gain bound becomes

$$
U(D)=
 \operatorname{mean}_t(d_t^\mathsf{T}K d_t)
 +\lambda^{-1}M_q\big(\operatorname{mean}_t[(B_t^\mathsf{T}-K d_t)_i^2]\big).
$$

The formula uses already-conditioned K and B for the same target moment. The exact fixture checks the condensed algebra independently. The Lean core certifies the general trial expression. It does not certify floating Gram construction, approximate solves, or rounded final evaluation. Validating a numerical upper bound still needs a separate outward-error contract. The top-quota operation is only a support value in a bound and requires no selection identity to be emitted.

## Exact examples

With $H_0=I$, four candidates $e_1,e_1,e_2,e_2$, two targets $e_1,e_2$ and quota one, the E561 full-pool and separable bounds are $4/3$ and 1 in target-sum units. Uniform fractional weights $1/4$ yield gain $2/3$. All four sensitivities equal $4/9$, so the checked tangent gap is zero and $2/3$ is the global fractional optimum. Any integral design has gain $1/2$. The strict integrality gap is $1/6$. Even the imperfect trial $z_t=b_t/2$ gives upper bound $3/4$ and solve-error cost $1/12$. Dividing all these values by two gives the mean versions.

E569's fixed E545 reference and audit ceilings were above the registered .02 gain. This package proves a different, potentially tighter bound and supplies no new result on either protected moment. Any future use must keep the target moment and archived comparator aligned and stay within that role's separate authorization. The package runs no selection, solver training, protected work, or benchmark inference.

## Replay

The two new modules are [FractionalRidgeTangent.lean](FractionalRidgeTangent.lean) and [FractionalQuotaCertificate.lean](FractionalQuotaCertificate.lean). Their inherited E561 imports are byte-exact and excluded from the count. The 48 generated finite cases compare exact rational primal and condensed calculations and cover 672 feasible grid points. The named examples verify the reduction and integrality gaps independently.

Use Lean 4.23.0, built Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.11 or newer.

    ./check.sh /path/to/mathlib /path/to/lean/bin/lean python3.11
