# E687 Exact radial width on a common visible rectangle

For real symmetric positive-definite `M`, write `e(k)=kᵀMk`. Given a fixed visible anchor `k₀`, the radial score `−(q−k)ᵀM(q−k)/2` gives the anchored score

```text
qᵀM(k−k₀) − (e(k)−e(k₀))/2.
```

The corresponding matrix factors into the lifted query rows `[qᵀ,1]` and the centered, augmented key columns `[M(k−k₀); −(e(k)−e(k₀))/2]`. The main Lean theorem gives full rank `d+1` exactly when the lifted query matrix has rank `d+1`, the unweighted centered key-difference matrix has rank `d`, and the energy-difference row lies outside the span of the key-coordinate rows. The proof uses the maximal inner-dimension rank of a product, then a one-row augmentation theorem. A scalar row adds an image direction precisely when it acts nontrivially on some vector in the original map's kernel. The proof constructs a preimage of any requested augmented output from that kernel direction.

The energy row is in this span exactly when all visible keys lie on a common sphere in the chosen metric. If `Δe=wᵀΔK`, invertibility gives a center `c` with `2Mc=w`; equal translated squared energies verify the claim. Conversely, any common center gives the coefficient row `2(Mc)ᵀ`. Euclidean unit keys can therefore contribute the extra dimension with anisotropic `M`. If the lifted queries are affinely dependent, or their key differences miss some dimension, the full extra rank is impossible for this rectangle. The theorem concerns the rank of anchored **log probabilities** after correcting an independently fixed relative bias. Same-row softmax denominators, extra visible keys, arbitrary row constants and a common positive inverse bandwidth preserve the relevant rank. The claims concern this one fixed visible rectangle and exact score geometry.

## Constructive separation

Use unit keys `e₁,−e₁,e₂,−e₂`, unit queries `e₁,−e₁,e₂`, the first key as anchor, and `M=diag(1,2)`. The exact anchored scores are

```text
[-2, -3/2, -3/2]
[ 2,  1/2,  1/2]
[ 0,  3/2, -5/2]
```

Their determinant is `−8` and rank is `3`. Every width-two dot re-embedding has anchored rank at most two, even when it chooses completely different embeddings. In the example the original diagonal dot retains all 48 pairwise orders and ties under these same queries and keys. Matching every top choice therefore gives a strictly weaker test than matching the finite row probabilities.

## Interpretation and replay

The existing KAM `docs/research/AttentionGeometry.lean` proves the radial score expansion, the key-energy correction, general finite log-odds rank and achievable unrestricted factorization width. E687 adds the exact full-rank condition for a fixed radial factor, the metric-sphere witness, and an explicit order-preserving separation. The distinction concerns exact representational capacity under common visibility and a prescribed relative bias.

Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87` and Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` verified all 32 theorem declarations with warnings treated as errors. The audit records only `propext`, `Classical.choice`, and `Quot.sound`. The standalone exact Python fixture checks 512 generated positive-definite two-dimensional rectangles and the fixed witness, anisotropic sphere subset, isotropic negative control, dependent-query negative control, and invariance across all four anchors of the witness.

```sh
./check.sh /path/to/built/mathlib /path/to/lean4.23 python3.11
```
