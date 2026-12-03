# E691 · Minimum shared dot-softmax width for fixed-value readouts

Fix a nonempty finite bank $y_i$ in a real Euclidean space. Let $r=\dim\operatorname{aff}\{y_i\}$. A probability row $p$ writes $\sum_i p_i y_i$. A replacement head uses fixed shared keys $k_i\in\mathbb R^d$ and a freely chosen query $\theta\in\mathbb R^d$. Its dot-softmax row multiplies the same original values.

**The minimum width that matches every strictly positive row's written value is exactly $r$.** Width $r$ works with the affine coordinates of the fixed value bank as shared keys. Each readout may choose its own query. The output equivalence can coexist with different probabilities, strict winning keys and training behavior. The existence proof applies standard exponential-family mean-parameter geometry. Wainwright and Jordan give minimal-family uniqueness and interior surjectivity in Proposition 3.2 and Theorem 3.3. [Wainwright and Jordan (2008), §3.5.2](https://www.cs.columbia.edu/~blei/fogm/2023F/readings/WainwrightJordan2008.pdf#page=65)

## Sufficiency

Choose an affine origin and orthonormal coordinates $x_i\in\mathbb R^r$ for the fixed bank. For $p_i>0$ with $\sum_i p_i=1$, set $\mu=\sum_i p_i x_i$ and $a_i=x_i-\mu$. The $a_i$ span the cleaned coordinates and $\sum_i p_i a_i=0$. For fixed positive baseline weights $b_i$, define

$$
F_\mu(\theta)=\log\sum_i b_i\exp(\theta\cdot a_i).
$$

The $b_i=1$ choice is ordinary dot-softmax. Other positive $b_i$ correspond to fixed logit offsets $\log b_i$. For every unit $u$ some $u\cdot a_i$ is positive. Otherwise the positive weighted average of nonpositive projections could be zero only if all were zero, which contradicts spanning. The continuous finite maximum $h(u)=\max_i u\cdot a_i$ has minimum $c>0$ on the compact unit sphere. Thus $F_\mu(\theta)\geq\log(\min_i b_i)+c\|\theta\|$. A compact sublevel argument gives a global minimizer.

Let $q_i=b_i\exp(\theta\cdot a_i)/\sum_j b_j\exp(\theta\cdot a_j)$. The directional derivative along $u$ is $\sum_i q_i(u\cdot a_i)$. The Hessian quadratic form is $\operatorname{Var}_q(u\cdot a_i)$. With each $q_i>0$, zero variance forces a common projection. Centering with the original $p$ forces that common projection to vanish, and spanning then forces $u=0$. This proves strict convexity in cleaned coordinates. At the minimum, $\sum_i q_i a_i=0$, so $\sum_i q_i x_i=\mu$. Replacing $a_i$ by the fixed keys $x_i$ adds the same $\theta\cdot\mu$ to every logit and preserves $q_i$. Affine transport returns the original written value. For $r=0$, all bank values coincide and the zero-dimensional query space consists of one point.

Positive rows produce relative-interior means. At any positive row, small changes to the coefficients of an affinely independent $r+1$-point subbank span an open neighborhood of the mean while keeping every probability positive. Conversely, for a relative-interior target $\mu$ and a known positive-row mean $\mu_0$, $\mu+\epsilon(\mu-\mu_0)$ is in the hull for sufficiently small $\epsilon>0$. Mix a representing row for the extrapolate with the positive row for $\mu_0$ to obtain a positive row for $\mu$. The covered readouts are exactly the relative interior. A point on a proper exposed face requires a limiting query or an explicit support mask.

The Lean uniqueness proof uses the strict exponential tangent directly. At a stationary query and for $v\ne0$,

$$
\frac{\exp F_\mu(\theta+v)}{\exp F_\mu(\theta)}
=\sum_i q_i\exp(v\cdot a_i)
>\sum_i q_i(1+v\cdot a_i)=1.
$$

The fitted $q$ is also the unique minimum of relative entropy against $b/\sum_i b_i$ over all probability rows with mean $\mu$. Substituting its affine log-ratio shows that any matching row $p'$ has objective gap $D(p'\,\|\,q)$. This is the finite relative-entropy projection identity. [Wainwright and Jordan (2008), §3.6](https://www.cs.columbia.edu/~blei/fogm/2023F/readings/WainwrightJordan2008.pdf#page=66)

## Sharp necessary width and fixed masks

For arbitrary fixed width-$d$ keys and finite fixed offsets, the written-coordinate map is smooth $T:\mathbb R^d\to\mathbb R^r$. On each closed finite box of queries its derivative is bounded and $T$ is Lipschitz. For $d<r$, cover such a box by $O(\varepsilon^{-d})$ boxes of side $\varepsilon$. Their images fit in $r$-dimensional boxes of side $O(\varepsilon)$ and total volume $O(\varepsilon^{r-d})$ tending to zero. The image of each closed box thus has $r$-dimensional measure zero, and so does the countable union covering the entire query domain. Positive-row means contain an $r$-dimensional open set, so the image cannot contain them all. The $d=0<r$ case is a singleton image. The lower bound allows arbitrary selection of a query for each target readout and relies on the smooth map from a query to the output of one head with fixed keys.

For a fixed nonempty mask $M$, the active value affine dimension is $r_M$. Reusing full-bank affine coordinates suffices for every mask. More sharply, for a fixed finite collection of allowable masks, the minimum **shared** width is $d=\max_M r_M$ if queries may depend on the mask. For each mask select a basis of its difference span. For some projection into $\mathbb R^d$, that projection is injective on every such span simultaneously. Indeed, for each positive-dimensional span, a specified $r_M\times r_M$ minor is a nonzero polynomial in the projection entries, since some linear projection sends that span's basis to the first coordinate vectors. The product over finitely many spans is a nonzero polynomial and takes a nonzero value somewhere in real space. Use these projected coordinates as the shared keys. Any mask-specific linear score pulls through the injection of its difference span and extends to a linear functional on $\mathbb R^d$. The active logits then agree up to a common constant. The lower bound for a largest mask proves sharpness. The same argument allows fixed positive base weights on the active keys.

## What equal readout identifies

For value keys $0,1,2$, the row $(3,74,63)/140$ strictly prefers the middle key. Query $\log 2$ produces $(1,2,4)/7$, which strictly prefers the last key. Both write $10/7$. With affinely independent values a written value determines the probability row. With affine dependence, a nonzero signed coefficient perturbation of zero mass and zero value gives distinct positive rows of the same readout for sufficiently small perturbations.

The width concerns exact real scores, all positive target rows, and a replacement key table selected from the fixed values. A finite evaluation roster can require less width. Shared learned input maps, bounded query norms, finite-precision execution, input-dependent banks and hidden masks give distinct feasibility questions. Equality downstream requires the downstream inputs other than the written value to agree.

## Replay and formal scope

The Lean source proves compact positive support, the coercive bound, existence of a global minimum, the derivative stationary condition, strict uniqueness, key-translation invariance, exact vector readout, the zero-dimensional branch, affine transport and the exact changed-winner real-softmax witness. Its general statement uses proper real inner-product coordinates and full centered span. Finite-dimensional Euclidean coordinate spaces satisfy properness. The lower bound, simultaneous-mask projection, relative-interior characterization, Hessian formula and entropy interpretation are paper proofs here. The earlier E469 certificate separately checks the directional Hessian identity. The earlier KAM fixed-value span result concerns the differential output rank. E691 addresses exact global readout reachability and minimum shared width. [Earlier fixed-value differential context](../../../docs/research/FORMAL_VERIFICATION.md) · [Earlier E469 curvature proof](../retrieval_shared_mass_lean/RidgeLikelihoodCertificate.lean)

Run ./check.sh with the built Mathlib path, absolute Lean executable path and optional Python 3.11 executable. Lean 4.23.0 and Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6 are pinned. The script compiles with warnings as errors, checks all 15 axiom reports and replays 162 exact scalar moment checks, 144 square moment cases, 3,456 positive covariance checks and 126 one-dimensional shared-key cases across square pair masks. The independent fixtures use exact fractions.
