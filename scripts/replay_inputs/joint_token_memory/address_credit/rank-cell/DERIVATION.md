# The geometry of a hard shortlist

Fix the key vectors and let the query (q) move. A key (a) ranks above (b) whenever (qcdot(a-b)>0). The vectors on the tie boundary satisfy (qcdot(a-b)=0), so (a-b) is normal to that hyperplane. For a perturbation (delta), the score gap changes by (deltacdot(a-b)). Cauchy–Schwarz bounds the magnitude of that change by (|delta||a-b|). Dividing the original positive gap by the norm of its normal vector gives the largest guaranteed open ball for this pair. Moving along the negative normal by that exact distance reaches a tie.

A shortlist requires every selected position to beat every excluded position. Its region is the intersection of these pairwise half-spaces. The closest boundary is given by the minimum of the normalized gaps across selected and excluded pairs. This explains why the smallest raw score gap can be misleading. Two near-parallel keys change relative score slowly as the query moves. Identical keys stay tied for every query.

For a worked example, fix four unit keys at right, up, left and down. At (q=(0.6,0.8)), the top two are up and right. The right and left keys have gap (1.2) and separation (2), so the distance to their tie is (0.6). The closest crossing swaps right for left. If both hold the same correct value, the retrieval list changes and the answer remains accessible. If the up key alone holds the value, that small crossing also preserves it. Exact list stability and value retention are distinct measurements.

[Lean verifies the pair stability, attainment, and shortlist conditions](KamRankCell.lean) in a real inner-product space. The [axiom audit](KamRankCell.audit) uses only standard axioms. Pair comparisons depend on the query embedding with keys held fixed. The result concerns perturbations of this embedding.
