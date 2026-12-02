# Error in a shared key score estimate

Two queries have fixed score fields s₁ and s₂ over the same inventory. Define the directional half-gap for keys a and b as H = ((s₁−s₂)(a)−(s₁−s₂)(b))/2. Use the same estimated center c(k) for both score fields and subtract it before ranking. Its error relative to the exact pair midpoint is e(k) = (s₁(k)+s₂(k))/2−c(k).

The adjusted directed margins are H + e(a)−e(b) and H − e(a)+e(b). Their minimum is exactly **H − |e(a)−e(b)|**. For a target floor m, both margins attain at least m if and only if |e(a)−e(b)| ≤ H−m. Both are strict if and only if H > |e(a)−e(b)|.

This connects the paired oracle to a score center estimated using ordinary inference features. A constant error over keys changes neither ranking. What matters is the error contrast across the required pair. If every error lies between L and U, then the contrast is at most U−L. When both extremes occur, the smallest worst absolute error after a common scalar shift is (U−L)/2. A uniform unshifted error bound ε gives a sharp 2ε margin penalty. For example, when the ideal half-gap is 1, an error of +0.4 on one key and −0.4 on the other leaves a minimum of 0.2. At +0.5 and −0.5 the same half-gap leaves a tie.

The theorem assumes frozen scores and the same center for the two aligned queries. It gives exact directional feasibility and leaves availability at top k, calibration, and prediction of the center for unseen inventories as empirical questions.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.11+.

    ./check.sh /path/to/mathlib /path/to/lean python3.11

This compiles the 12 theorem statements with warnings as errors and checks their standard axioms. An independent rational fixture checks every one of 118,098 oriented cases over the three-key grid, plus a sharp two-key family.
