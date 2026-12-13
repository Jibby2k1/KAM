# A readable direction can be unusually sensitive

One CPU start at 128 updates, 64 positions per source, dot and radial, three training conditions. Matching edit length and final radius succeeded for all 768 recipient measurements. Only one also matched local output sensitivity within a factor of 1.25. The causal comparison lacks coverage.

![Median sensitivity relative to closest and average controls](sensitivity.png)

At every sampled recipient the probe direction had greater local output sensitivity than the selected pair average. Across 12 rows the median ratio ranged from **4.66 to 9.89** against the closest sampled pair. It ranged from **9.45 to 22.56** against the mean of all 16 pairs. The median ratio was largest with training-only supervision in each architecture and source. This is a post hoc comparison on one start. A different search could find closer directions. High sensitivity alone does not establish that the decoder benefits from the marker.

[Aggregate sensitivity and numerical checks](sensitivity.csv) · [Plot](chart.py) · [Interactive geometry](https://www.raulv.dev/KAM/results.html#radius-control)

## Did matching the radius change the diagnosis?

![Geometric control and change in next-token loss](controls.png)

The revised control eliminated the radial discrepancy. Comparing all recipients without sensitivity filtering, the median absolute change in the 12 row contrasts was 0.78 millinats. No row changed sign. Across all six fits, removal relative to either control looked beneficial on the sampled XSum positions and harmful on arXiv. Those comparisons are confounded by sensitivity. Only two original edits and one revised edit passed the sensitivity criterion, with one in common. A missing estimate in the table means zero eligible recipients. These observations cannot establish a marker-specific improvement or a difference between attention architectures.

## What the comparison holds fixed

A decoder combines some adjacent word fragments. The first block produces a 192-dimensional vector. A trained linear reader estimates whether a combination took place. We take 128 training windows per source, estimate the mean and covariance, and mix 5% of the mean variance times identity into the covariance. We then measure geometry in whitened coordinates. A unit of length is relative to this fitted metric. The reader is a covector, so whitening transforms its coefficients differently from a displacement.

In that coordinate system, erasing the centered reader coordinate c moves the state by |c| and changes the reader's log odds to their value at the fitted mean. A move perpendicular to the reader holds the log odds fixed. We compared two ways of making perpendicular edits.

- The original comparison shifts along a random direction in both signs. Its average squared distance from the center grows by c². Erasure reduces it by c².
- The revised comparison keeps the displacement length and reaches the same final radius as erasure. The two signs share an inward component. They are distinct only away from the boundary. The [geometric proof](radius/README.md) identifies the feasibility condition and the remaining asymmetry.

The original control selects the closest of 16 directions by log sensitivity. The revised one uses the closest of 16 pairs by log mean sensitivity. We estimate the variance of directional logit derivatives under the original predicted probabilities by central differences at ±0.05. [Finite-law identities](fisher/README.md) · [Differentiation and numerical checks](calculus.md). Similar sensitivity can coexist with opposite effects on the correct answer.

## What we measured

These are early CPU runs at one new start, 128 updates of 4,800 targets. Each condition edits the first block at zero-based position 95. The chart uses the next-token loss there. Each row samples every fourth article among the first 256 previously scored articles. The same 64 recipients per source recur across all conditions. B is the baseline, F adds the input marker, T supervises the reader during training. We compare inside one trained state at a time. The 12 rows are dependent.

Positive excess cost means erasure hurt more than the average of the paired control edits. The chart includes every recipient. The [table](scores.csv) also gives separate estimates for sensitivity ratios within a factor of 1.25 and the paired change on common eligible recipients. All loss differences are millinats per target. Since candidate selection changes too, differences between controls cannot be attributed solely to radius. Neither control guarantees a typical state under the real data distribution.

## Verification and limits

The two implementations give identical recipient coordinates, raw removal losses, marker values, swap losses and sensitivity estimates for the original direction. The CPU pilot used a denominator floor of 1e−14. The recorded radius, displacement and log-odds checks directly test the resulting movements. The formal proofs apply to exact arithmetic. They do not certify trained models, floating-point code, or the usefulness of the feature.

[CPU design](PLAN.md) · [Training](pilot.py) · [Original edits](original.py) · [Revised edits](intervention.py) · [Control construction](null.py). Training requires the arrays listed in shared.sha256. The aggregate release excludes those arrays and individual model outputs.

For reproducibility, use original_pilot.py with seed 48107, architecture dot or radial, arms BF. Use pilot.py with the same seed and architecture, arm T. The first CPU attempt at T failed the dot gradient-scale check on three updates. Its companion ended without a saved T result. Both T runs were repeated with float64 norm accumulation and the original tolerance. The gradient scaling is inactive for B and F. [Checks](check.py) test paired initialization, the nearest sensitivity choice and the geometry of each accepted edit. The early CPU results do not establish performance after 2,048 updates.
