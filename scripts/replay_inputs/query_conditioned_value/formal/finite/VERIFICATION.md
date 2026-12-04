# Centered key–value geometry for a finite record bank

Fix the same finite bank for all terms and real weights $p_i$ with $\sum_i p_i=1$. Let $\bar k=\sum_i p_i k_i$ and $\bar v=\sum_i p_i v_i$. Lean checks the following entrywise identities and their matrix factorization.

$$
\begin{aligned}
C
 &= \sum_i p_i k_i v_i^\top - \bar k\bar v^\top \\
 &= \sum_i p_i(k_i-\bar k)(v_i-\bar v)^\top \\
 &= \tfrac12\sum_{i,j}p_i p_j (k_i-k_j)(v_i-v_j)^\top
  = K_c\operatorname{diag}(p)V_c^\top.
\end{aligned}
$$

Here $K_c$ and $V_c$ use the centered records as columns. Expanding the double sum leaves two same-record moments and two products of separate means. Normalization is the only weight assumption for these identities. A probability-weighted model additionally has $p_i\ge0$.

## Rank and projection

The normalized weight vector is nonzero. The centered columns obey $K_c p=0$ since $\sum_i p_i(k_i-\bar k)=0$. Rank–nullity then bounds $\operatorname{rank}(K_c)$ by the number of records minus one. The matrix product cannot increase the left factor's rank. Lean checks the general bound and its four-record specialization $\operatorname{rank}(C)\le3$. Zero-weight slots can be dropped first to obtain the same bound for the active support. For two records the exact formula is the single outer product $p(1-p)(k_0-k_1)(v_0-v_1)^\top$. The four-record bound is sharp. With equal weights, choose both key and value records to be $e_1,e_2,e_3,-\mathbf 1$ in three dimensions. Their means vanish and $C=(I+\mathbf 1\mathbf 1^\top)/4$ has eigenvalues $1,1/4,1/4$.

For fixed projection matrices $B$ for keys and $D$ for values with the same number of output rows, each diagonal entry of $B C D^\top$ is the weighted sum of the two centered scalar projections multiplied slot by slot. Thus $\operatorname{diag}(B C D^\top)$ is the centered part of the projected paired write. The raw paired write also includes $(B\bar k)\odot(D\bar v)$. Under invertible input-coordinate changes $k\mapsto Gk$ and $v\mapsto Hv$, the covariance transforms as $C\mapsto G C H^\top$. Its rank is invariant. The fixed projected read also stays invariant when the maps are expressed in the new coordinates as $B G^{-1}$ and $D H^{-1}$. Coordinate entries and Euclidean singular values generally depend on the chosen bases under arbitrary invertible changes. The diagonal readout or the final query-conditioned read can discard even nonzero covariance.

These are exact identities for a fixed selected bank and realized normalized real weights. They give a representation bound for a bank of four selected records. Record selection, finite-precision normalization, the contrasts learned during training, and the native response to intervention remain separate empirical questions.

[Worked course figure](https://www.raulv.dev/KAM/retrieval-geometry.html#finite-bank-covariance) · [Exact plot fixtures and renderer](plot_finite_bank_covariance.py)

## Replay

Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean`. Lean 4.23.0 with Mathlib 4.23.0 verifies seven theorems with warnings treated as errors. The saved `#print axioms` audit contains only `propext`, `Classical.choice` and `Quot.sound`.
