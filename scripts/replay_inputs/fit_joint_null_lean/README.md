# E634 · Low-rank directions invisible to within-bank contrast energy

This exact finite-dimensional result follows the independently frozen E634 prospect with SHA-256 `0dbbf9716e061f345cf5b02d27c49ad3d62c112867133d0f406336a484b75a93`. The replay uses generated fixtures. It requires no native candidate banks, model data or evaluator outputs.

## Certificate

Let query and key dimensions be `p,d`. Write the residual score as `qᵀWk`. Select `t` omitted endpoints and collect their query rows in `Qomit`. The annihilator has dimension `p−rank(Qomit) ≥ p−t`. For any `r≤p−t`, take `r` independent columns `L` in that kernel. Multiplication `A ↦ LA` is injective on the `r×d` coefficient family because `L` is injective on every column of `A`. Every resulting matrix has rank at most `r`. Every omitted endpoint has zero residual score against every key.

At each remaining endpoint `e`, choose one anchor key and let `aₑ` be the number of other key ordinals. Map `A` to the vector of anchor-relative residual scores on those ordinals. The map is linear and its output space has dimension `m=Σₑ aₑ`. Rank–nullity leaves kernel dimension at least `rd−m`. If `m<rd`, some nonzero `A` is in the kernel and its lift `W=LA` is nonzero. The dimension bound counts constraints even when some query or contrast vectors are dependent. If removing exactly `p−r` endpoints, choosing the widest banks minimizes this remaining count. The theorem works for any omission set meeting the hypotheses.

Anchor equality makes the residual constant across its bank. Subtracting two anchor equalities proves zero change for every pairwise margin. Adding the constant to the original scores preserves strict order, equality and all conditional softmax probabilities over the original bank. Exact invariance concerns these fixed candidate inventories and original score arithmetic. It supplies no finite-precision activation or inference guarantee.

An injective product score map with positive weights detects every such nonzero residual. One explicit sufficient condition is that each of the two marginal feature matrices `Q,K` has a left inverse on the recorded coordinate space. Then the independent grid `Q W Kᵀ` identifies `W` by left and right multiplication. The theorem takes those exact premises as inputs and does not infer them from a numerical conditioning threshold. The proof does not identify the smallest possible rank, train a model, or measure transfer to a new candidate inventory.

## Checked statements and generated controls

`exists_invisible_low_rank_detectable` is the combined existence theorem. The module also checks the quantitative kernel lower bound, the exact omitted-query dimension, lift injectivity and rank, anchor and pairwise equivalence, common-shift order and softmax, and product-grid detection using supplied left inverses. This uses classical rank–nullity and finite matrix algebra.

The independent rational replay uses `p=d=3,r=1`, two omitted endpoints and two remaining anchor equations. Its nonzero residual has rank one, zero within-bank score-difference energy and uniform Cartesian-reference energy `1/8`. Two endpoints have a nonzero common query shift. All 40 ordered pair margins and normalized rational weights are checked. At the boundary `m=rd=2`, two separate fixtures show a trivial kernel and a positive-dimensional kernel, respectively. The latter retains product detectability.

## Replay

Use a built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0, and Python 3.11 or later.

```sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

The wrapper checks source hashes, compiles with warnings as errors, verifies the standard axiom list and regenerates the exact rational receipt.
