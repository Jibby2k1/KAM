# Feasibility and margin of finite shared retrieval comparisons

A retrieval block contributes an oriented comparison feature for each required winner–rival pair. A finite, nonempty collection of such features is `D={xᵢ}`. A single score vector `w` must satisfy all blocked inequalities `⟨w,xᵢ⟩>0`. Adding blocks with a shared parameter can introduce contradictions even when each block is feasible by itself. Duplicate feature vectors add no new feasibility constraints.

The formal certificate is a nonnegative convex combination `Σ aᵢ xᵢ=0` with `Σ aᵢ=1`. Any proposed strict scorer has a positive weighted sum of the same margins, a contradiction. For unrestricted `w` the certificate is complete. If zero is outside the hull, its nearest point `p` supports the hull and `⟨p,xᵢ⟩≥‖p‖²`. The normalized scorer `p/‖p‖` attains the largest possible common margin `‖p‖` under the norm budget `‖w‖≤1`. The certificate of optimality is the same nearest point as a convex combination of the constraints. Its inner product with any norm-bounded scorer is at most `‖p‖`. If zero is in the hull, the optimum margin is zero, attained by the zero scorer.

## Retrieval interpretation

For a full shared bilinear score `qᵀWk`, the comparison feature is `q⊗(k_winner−k_rival)`. The norm on the lifted weight vector is the Frobenius norm of `W`. The theorem covers any finite set of listed comparisons with fixed query/key features. A feature with zero margin remains an unresolved strict comparison, regardless of model-specific tie breaking. The result does not impose unlisted comparisons, quality over unseen blocks, fixed factor rank, symmetry, positive semidefiniteness, or compatibility with an optimizer.

A standard unconstrained linear scorer cannot remove a zero witness by changing the score coefficients, applying a common injective linear reparameterization of the feature lift, or giving each comparison a positive rescaling. Equal shifts across keys at one query also cancel in differences. A key-dependent energy term can genuinely change the comparison lift. The exact generated example queries at 1 and wants key 1 above both keys 0 and 2. The two raw scalar differences are +1 and −1, so one dot slope cannot satisfy both. The radial score `−(q−k)²` gives the middle key score 0 and both rivals score −1. This concerns the energy-dependent difference in score, with no claim that a radial metric fixes arbitrary blocked panels. A fixed norm-one scorer is robust to all paired perturbations strictly smaller than a certified margin in the same feature space.

Separation in the full bilinear lift is insufficient for small learned width. Two shared queries and two shared ordered key differences produce the desired raw signed comparison pattern

    +  +
    +  −

A width-one dot score makes every two-by-two determinant vanish, while this prescribed pattern forces the determinant negative. Width two realizes the exact matrix `[[1,1],[1,−1]]`. This is a width obstruction for that block, separate from a zero convex witness for an unrestricted linear lift. The policies must share both query and key coordinates across the four pairs. Unconstrained pair-specific scoring is outside the premise.

## Replay

Use Lean 4.23.0 and a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

    ./check.sh /path/to/mathlib /path/to/lean python3

The replay compiles all 15 theorems with warnings as errors, audits every theorem for the standard Lean axioms only, and independently reconstructs the exact rational fixture. The fixture covers 639 generated two-dimensional feature sets, four extra named hull cases and 625 small rank-one tables, with certificate checks in exact arithmetic. It does not rerun a learned model or access any retrieval examples.
