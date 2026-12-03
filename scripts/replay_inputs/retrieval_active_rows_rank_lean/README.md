# E606 · Active comparison rows, shared spans and rank

The exact minimum-norm fit uses one Frobenius objective on the effective residual matrix. It has a different interpretation from a retrieval training loss or a penalty on two individual factors. For the registered comparison feature x_j, let b_j be the required residual margin beyond the baseline and s_j(W) = ⟨W,x_j⟩ − b_j. Feasible W has all s_j≥0. Given a nonnegative multiplier λ, let C = Σ_j λ_j x_j and D = 2Σ_j λ_j b_j − ‖C‖².

## Exact gap and comparison granularity

    ‖W‖² − D = ‖W − C‖² + 2 Σ_j λ_j s_j(W).

A verified gap ε bounds the squared distance to C by ε. Any row with λ_j>0 has slack at most ε/(2λ_j). At zero gap, W=C and all positive-price rows are tight. If C is feasible and exactly complementary, it is the unique unrestricted minimum-norm solution. Deleting any subset of zero-price rows preserves that same unique optimum. Identical comparison rows admit arbitrary splits of the same multiplier mass, with unchanged dual value, center and weighted slack. Interpret exact-row or endpoint aggregates accordingly. These are finite complementary-slackness statements in the classical multiplier framework. [Kuhn and Tucker, 1951](https://digicoll.lib.berkeley.edu/record/112776)

The support of one dual certificate can explain an optimum without identifying every constrained direction. For x≥1 and x+y≥1/2, the unique unrestricted minimum is (1,0), and the second row has positive slack and zero price. The second row nevertheless fixes the strict sign of x+y for every feasible point. Removing it permits (1,−2). This differs from a direction absent from all observed rows. The exact gap is a statement about the specified feasible objective, with no implication about convergence of an arbitrary optimizer.

## Shared spans preserve rank

For shared orthogonal projectors P_Q and P_K onto the spans of the observed query operands and observed signed key differences, define W_box = P_Q W P_K. Every original bilinear comparison is unchanged. The rank cannot increase, and the squared Frobenius norm cannot increase. Indeed if W=UVᵀ, then W_box=(P_Q U)(VᵀP_K), with the same number of factors. Its rank also lies below both projector ranks. Thus a rank budget at least the smaller observed shared-span rank places no further restriction on achievable training margins under any Frobenius budget.

The actual comparison span can be smaller than the full Cartesian product. Projection onto that smaller span always preserves the observed linear measurements and decreases or preserves norm. The same projection can increase rank. For finite coordinate measurements, this has a sharp classification. Keeping coordinates from an observation mask preserves width one for every input exactly when its support is a Cartesian rectangle, including the empty mask. Necessity follows by masking the rank-one all-ones input, then using its two-by-two minors. A rectangle is a pair of diagonal projectors and preserves every rank budget.

## Sharp distinction at a fixed rank

Take two diagonal constraints W₀₀,W₁₁ ≥ 1. The unrestricted minimum squared norm is 2 at I. The rank-one minimum squared norm is 4. Both optimal rank-one matrices have ones on the diagonal and off-diagonals either both +1 or both −1. They give opposite held signs while agreeing on all training rows, optimal value and rank. The true observed-span projection sends both to I, which has rank two. Thus the unobserved coordinates can be needed for low-rank feasibility while their sign stays unobserved.

The constraints |W₀₁|≤1/2 have zero price and strict slack at the unrestricted optimum I. Adding them leaves that optimum at squared norm 2. The rank-one optimum instead rises sharply from 4 to 25/4, attained at diagonals 1 and off-diagonals (1/2,2) or (−1/2,−2). Deleting zero-price rows is an unrestricted result. A claim that the same rows are immaterial for a rank-constrained learner requires a separate certificate.

## Prospective interpretation

1. Authenticate a feasible original residual and the exact nonnegative dual trial before interpreting a gap. If intervals overlap widely, preserve uncertainty about optimization. A finite prospective diagnostic could report normalized gap, distance bound and weighted residual row/slack mass by exact duplicate class and source component. Multiplier support by itself is solver- and representation-dependent.
2. Construct query and signed key-difference spans from fit rows before any assessment. Distinguish shared Cartesian compression from any finer per-query row projection. Certify exact rank or bound it with explicit outward arithmetic. If the declared model rank already covers the smaller shared span, width cannot explain a miss on the registered training constraints. A small rank in the shared span does not establish that the observed dyads span their entire Cartesian product.
3. Separately test whether held contrasts vary within equal-observation, equal-cost feasible sets. Opposite signs at the same optimal rank and norm demonstrate underdetermination for the registered training problem. The detectable active set or the outcome of one numerical optimizer cannot substitute for that witness. If a truncated norm-constrained candidate fails but neither rank feasibility nor optimality is certified, the reason stays open.

E593 supplies a weighted norm/rank obstruction and E604 supplies exact lower objective values. E497 addresses ridge loss and unrestricted linear observation fibers, and E493 changes a factor along a train-null query direction. E606 adds an exact gap decomposition, a deletion contrast, rank-safe shared-span compression, and a complete coordinate-mask classification with sharp rank-constrained examples. These are scoped consequences of standard linear algebra and convex duality. No new general-purpose optimizer or learning claim is proposed.

## Replay

Use the pinned Lean 4.23.0, compiled Mathlib at 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.11+. The package checks 19 Lean theorems with warnings as errors, recompiles a standard-axiom audit, and independently tests 3,125 rational gap cases, all 592 masks across three finite shapes, 25 non-coordinate compressions and the sharp rank-one examples. No native data, models or remote computation are required.

```sh
sh check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11
```
