# High-variance directions do not preserve the hard shortlist

In the model trained with correct address labels, two key principal components explain 86.76% of development key variance. Keeping only those coordinates preserves 27.43% of nearby slots and 1.88% of distant slots on the opened probe, with no exact list recovered. Keeping eight directions explains 93.77% of key variance and preserves 57.32% of nearby and 28.86% of distant slots. The low-dimensional picture captures broad variation, while the omitted dimensions affect which addresses win.

The learned subspace is fit on 32 disjoint development hosts and tested on the same 32 previously scored FineWeb-Edu hosts as the hard-rank trace, across three paired seeds. Keep and remove interventions leave the original embedding normalization and candidate availability fixed. The two score parts add exactly. A random orthogonal basis supplies a matched-rank control. The learned bases use centered development key covariance, and the original unit vectors are projected without renormalization. A common key mean contributes the same score offset to every candidate for one query. It cancels in pairwise gaps and softmax probabilities, both before and after a fixed linear projection. The lost ranking information therefore lies in variation across candidate keys outside the kept axes. Centering the query has a different effect because the removed query vector pairs differently with each key. [Lean derivation](CenteringAsymmetry.lean)

| Model | Directions kept | Development key variance | Nearby slot overlap | Distant slot overlap | Distant correct recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary dot | 2 | 90.29% | 52.70% | 7.29% | 13.82% |
| Ordinary dot | 8 | 94.51% | 70.00% | 26.79% | 11.20% |
| Correct address labels | 2 | 86.76% | 27.43% | 1.88% | 13.82% |
| Correct address labels | 8 | 93.77% | 57.32% | 28.86% | 15.35% |
| Shifted labels | 2 | 95.20% | 38.90% | 6.64% | 11.20% |
| Shifted labels | 8 | 97.45% | 51.50% | 18.36% | 9.93% |

Distant recovery conditions on a lexical miss and the presence of a correct older token somewhere in the causal candidate pool. The full model recovers 11.49% for ordinary dot, 16.33% for correct address labels, and 10.50% for shifted labels. Correct-label PCA rank two loses 3.92 points of nearby recovery versus full [−7.81, −0.27] and 2.51 points of distant recovery [−5.29, 0.00], using paired host-and-seed intervals. It leads a random rank-two subspace by 3.25 points on distant recovery [0.61, 6.15]. Removing the top two directions while keeping their complement still recovers 15.84% of distant opportunities. That difference from the full score is unresolved, even though the selected slots differ. These outcomes distinguish selected identity from having any correct value.

If each candidate score changes by at most ε and the original boundary gap exceeds 2ε, no inside–outside pair can reverse. The checked [pair-order stability lemma](../../../../../docs/research/HardRead.lean) establishes the sufficient bound. On these low-rank distant comparisons the conservative certificate rarely applies. Its failure alone does not imply a changed list. The experiment checks actual lists independently and verifies every issued certificate.

The final CPU array 54416482 uses the deployed top-k call for reference membership and a separate k+1 score query for the boundary gap. An earlier assay mixed tie conventions between the two calls. The corrected assay has exact full-space self-overlap in every case. The results identify directions used for the hard selection under the tested model and probe, with no downstream performance or circuit-localization claim.

```sh
mkdir replay
tar -xzf subspace-receipts.tar.gz -C replay
python plot_subspace.py replay replay/summary.json replay/subspace.png
cmp replay/summary.json subspace-summary.json
```

[Locked intervention and numerical check](SUBSPACE_EXACT.md)
