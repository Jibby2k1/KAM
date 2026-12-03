# What a matched negative switch changes

Take a fixed dense score residual matrix W. A training row uses query q, aligned gold key g and eligible rival k. Its oriented margin is the frozen baseline offset plus the matrix pairing of W with q⊗(g−k). The binary logistic loss is log(1+exp(−margin)). Lean verifies its exact directional derivative. In each row the negative gradient coefficient on the oriented feature is the logistic responsibility p(margin)=1/(1+exp(margin)).

## Same exposure, different first gradient

In the first assignment, pair q₁ with rival r and q₂ with s. In the swapped assignment, pair q₁ with s and q₂ with r. Both assignments use each query, each positive key and each rival the same number of times. The positive key remains attached to the original query. Their row-level query–rival observations differ.

At zero residual and zero baseline offsets both responsibilities are one half. The initial summed gradient of the first assignment minus the swapped one is exactly

~~~text
ΔG = (q₁−q₂) ⊗ (r−s) / 2.
~~~

The rank is at most one. Averaging the two row losses divides this expression by two. The initialized losses agree. Projecting the difference on a held contrast qₕ⊗kₕ gives half the product of the query and key alignments. The first dense plain-SGD margin shifts therefore agree exactly if either alignment is zero. A generated joint table with two independent query coordinates and four distinct key vectors has opposite held gradient projections +1 and −1, despite equal exposure and equal initial scalar loss.

For any permutation σ of a finite list of rival occurrences, the difference is half the sum of qᵢ⊗(kᵢ−kσ(i)). A finite occurrence permutation preserves the rival marginal under every real-valued test. Within any invariant block, the rival differences sum to zero. Subtracting one query anchor per block therefore preserves the gradient difference and makes one term per block vanish. Lean factors the corresponding matrix through the remaining occurrence coordinates and proves rank at most the number of occurrences minus the number of invariant blocks. A permutation cycle is one valid block. The independent rational replay reaches this bound on identity-basis query and key coordinates for all 872 permutations of sizes two through six.

## What stock margins can change

If the two assignments have the same responsibility within each query, even when responsibilities vary across queries, the same moment identity holds with qᵢ multiplied by its common pᵢ. If rival-specific stock margins differ, the unmatched responsibilities leave an additional gold-key term. A generated common stock matrix with only entry W₀₀=log(2) nonzero gives an exact determinant −1/12 and rank two for the same two-row switch. The two assignments still have identical exposure.

Lean verifies p′(m)=−p(m)(1−p(m)) and the global 1/4 Lipschitz bound. For a coordinate or fixed held linear functional whose features in the two assignments are zₐ,zᵦ, the departure from the zero-offset gradient difference is bounded by `(|mₐ||zₐ|+|mᵦ||zᵦ|)/4` per row. This applies at a finite point and measures the effects of supplied total margins.

E297 measures source dependence and source-connected components. E420/E422 and E651 vary observed pairings while preserving selected marginals and analyze support or rank. E526 supplies the included scalar logistic derivative. The new result identifies the dense paired-loss gradient and its alignment under an occurrence-preserving switch. It assumes legal rivals and frozen features. It makes no claim about sign identification, later optimizer steps, AdamW, parameter-factor updates or performance on the native E666 data.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.10 or later.

~~~sh
sh check.sh /absolute/mathlib /absolute/lean /absolute/python3
~~~

The checks compile the unchanged E526 dependency and all new Lean theorems with warnings as errors, audit standard axioms, and regenerate the exact rational receipt. The replay opens no native rows and runs no fitted model.
