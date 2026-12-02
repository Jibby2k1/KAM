# What observed query–key scores identify

Build a bipartite graph with separate vertices for queries and keys. An edge means the exact inner product on that pair was observed. A path can traverse an edge in either direction.

## A componentwise ambiguity at fixed width

Negate the query and key vectors in any chosen union of connected components. Every observed edge has equal endpoint signs, so it keeps exactly the same score. Each vector keeps its norm and dimension. A held query and two candidate keys outside the query's component give two cross-component scores that both negate when the query component is flipped. Their margin changes from `m` to `−m`. For a strict original margin, the two worlds require opposite answers. The candidate keys may be in one common component or in separate components.

A selector given identical allowed observations in both worlds has a common probability `p` of choosing one answer. Equal world weights yield accuracy `(p + (1−p))/2 = 1/2`. With an explicit abstention or strict tie counted as failure, the two selection probabilities sum to at most one and unconditional accuracy is at most one half. Observing additional information that distinguishes the worlds invalidates the equal-observation premise.

For raw features supported on coordinate subsets corresponding to the components, the sign flip can be implemented by negating columns of a shared linear projection. This matches the generated blocked-ranking construction without assuming per-vertex query or key lookup. The projected inner products remain in the same factor dimension.

## Exact-score rank-one completion

For rank-one factors with no zeros, equality of observed products from two worlds forces

    u′(q) / u(q) = v(k) / v′(k)

on each observed edge. This reciprocal ratio is constant along any path. A held exact score is therefore uniquely determined across all such rank-one worlds if and only if its endpoints are connected. An unconnected edge has an explicit sign-reversed completion. When both candidate scores are identified, their difference and strict comparison are identified too.

For three exact entries on a rectangle, the missing corner is `s(q₀,k₀) s(q₁,k₁) / s(q₁,k₀)` when the middle observed score is nonzero. The proof requires exact edge scores. Ranking labels or noisy values do not supply this formula. A connected three-edge example with zero factors permits both signs on the missing corner. At width two even three observed scores of 1 leave the fourth score ambiguous. The verified matrices `[[1,2],[1,1]]` and `[[1,0],[1,1]]` agree on the three observed entries while reversing the held comparison with the other key.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

    ./check.sh /path/to/mathlib /path/to/lean python3

The replay checks 19 theorems with warnings as errors and compares the complete standard-axiom audit. A separate exact rational program enumerates all 512 labeled 3×3 bipartite graphs. It reconstructs 3,195 connected rank-one scores from edge products alone and verifies 1,413 disconnected score reversals and 801 opposite strict two-candidate ranks. It also checks 512 supported width-three projection scores, 81 exact nonzero rectangle quotients, the two limitations above, and 65 binary correctness and abstention cases.
