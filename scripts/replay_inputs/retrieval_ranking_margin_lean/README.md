# A quantitative certificate for a held ranking

Let the held oriented comparison be `z = Σ aᵢ xᵢ + r`, where each `xᵢ` is a training comparison in the same real inner-product space and each `aᵢ ≥ 0`. Suppose the same scorer `w` has norm at most `B` and every training margin has a valid lower bound `⟨w,xᵢ⟩ ≥ γᵢ`. Then

    ⟨w,z⟩ ≥ Σ aᵢ γᵢ − B ‖r‖.

Linearity produces the weighted sum of the training margins. Nonnegative coefficients preserve every training lower bound, and Cauchy–Schwarz bounds the worst adverse contribution from the residual. A strictly positive right-hand side certifies the held ranking. If the measured margin is `mᵢ` and its absolute error is certified to be at most `εᵢ`, use `γᵢ = mᵢ − εᵢ`. An unqualified point estimate has no such guarantee.

The bound is sharp even when the held comparison lies outside the positive training ray and has a positive guaranteed margin. Use training `x=(1,1)`, weight 1, scorer `w=(3,4)`, residual `r=(−3/5,−4/5)`, and held vector `z=(2/5,1/5)`. Here `B=5`, `‖r‖=1`, and the training margin is 7. The held margin is exactly `7−5=2`. Scaling the same residual to length `7/5` makes the bound exactly zero and gives a nonzero held vector with zero margin. A strict sign at the original held vector still fails under sign-only training, even at the same norm budget, since `w=(−3,4)` gives positive training margin 1 and negative held margin `−2/5`.

Exact training margins do not control the residual in an uncovered direction if the norm budget is removed. Every scorer `(1,t−1)` gives training vector `(1,0)` margin 1, while the held vector `(1,1)` gets the arbitrary margin `t`. This complements the earlier sign-only cone result. A zero residual needs no norm penalty. For a nonzero uncovered residual, this certificate uses both numerical lower margins and a scorer norm budget.

For a fixed shared bilinear scorer, the comparison coordinates can be the outer products of each query with its oriented key difference. The corresponding scorer norm is the Frobenius norm of the weight matrix. The bound applies to any fitting subclass that satisfies the same margin and norm controls. The conclusion concerns fixed features and the stated norm and margin bounds.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

    ./check.sh /path/to/mathlib /path/to/lean python3

The replay checks the exact parent RankingHull and RankingCone source pins, recompiles the two dependencies and all 12 new theorems with warnings as errors, and compares the complete standard-axiom audit. An independent rational program verifies 1,024 generated margin/error bounds and six nonzero residual equalities, including the exact zero-surplus tie. All residual and norm checks in the fixture use rational arithmetic.
