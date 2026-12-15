# How many directions can attention see?

A 32-dimensional query cannot independently change 32 relative scores until at least 33 keys are present. Why? Pick a reference key. Every other key supplies one difference from the reference. With n keys that gives at most n − 1 independent constraints.

![Dimension and participation ratio against prefix length at initialization](rank.png)

## What the decoder already does before learning

Across 16 CPU starts, 32 second-batch windows and three first-block heads, every one of the 1,536 observations at length 33 reached numerical rank 32 with positions included. Removing position embeddings at key construction reduced the mean to 22.21. At initialization identical token IDs then produce identical keys. In every tested case the numerical rank attained the smaller of 32 and the number of distinct token IDs minus one.

Full rank does not mean every direction matters equally. Take the eigenvalues of the key covariance, divide each by their sum and call the fractions w. The participation ratio 1 / Σ wᵢ² equals the number of directions if all nonzero strengths are equal. For example two strengths of 0.9 and 0.1 give 1.22 effective directions. This is a continuous concentration measure. It need not count a particular subset of active coordinates.

| Prefix | Rank with positions | Without positions, mean | Effective, uniform | Effective, actual attention |
|---:|---:|---:|---:|---:|
| 16 | 15 | 11.55 | 7.29 | 6.98 |
| 33 | 32 | 22.21 | 9.76 | 9.44 |
| 64 | 32 | 31.22 | 12.55 | 12.24 |
| 150 | 32 | 31.95 | 15.13 | 14.89 |

Both effective columns include positions. Weighting keys by actual first-block attention was a follow-up after seeing uniform results. At length 33 the actual-attention means ranged from 8.78 to 10.20 across starts. Much of this concentration is already present at initialization. A later observation of low effective dimension needs this baseline before we attribute it to learning.

## What is exact?

Let pᵢ be the strictly positive attention on each unmasked key. Move the query by h with fixed keys and let dᵢ be the resulting score changes. The new probabilities are pᵢ exp(dᵢ)/Z. We checked in Lean that **the entire distribution is unchanged if and only if the weighted variance of d is zero**. In one direction, equal probabilities imply exp(dᵢ) = Z for every key. In the other, a sum of positively weighted squares can vanish only when every dᵢ equals the mean. The common shift cancels.

For scaled dot products this means h must be perpendicular to every key difference. The visible space is their span, which has the same dimension as the centered key matrix's rank. This last linear algebra application is separate from the [two Lean statements](Visible.lean) and [axiom audit](Visible.log). [Explore two keys](../key-metric/).

## Checks and limits

We used double precision, relative singular-value threshold 10⁻¹⁰, eleven prefix lengths, 16 starts and the same training batches as the [CPU replication](../quarter-step/). Subtracting the first key before centering makes exactly repeated rows give zero. All 33,792 prefix, head and position-condition checks attained the stated ceilings. Projecting a random edit onto the invisible subspace changed probabilities by less than 1.6 × 10⁻¹⁴ in the unscaled score fixture. The follow-up used actual scaled scores and independently recovered uniform participation ratios from covariance traces. A singleton has zero rank and undefined participation ratio.

These are dependent measurements of an untrained decoder. Full rank says nothing about optimization, value vectors or transfer. [Rank summary](rank.csv) · [Per-start weighted results](weighted.csv) · [Plot](plot.py).
