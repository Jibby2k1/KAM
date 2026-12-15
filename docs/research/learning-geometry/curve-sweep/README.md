# Which queries cross the learned boundary?

Between updates 128 and 512, a typical change in a bend was small enough that **less than one percent of a unit circle changed sides** on average in each of eight combinations of block and model. Moving a boundary has two effects. It can push an example across the line, or change the feature value while the example stays on the same side. Only the first effect requires changing the rule that selects the active side.

![One boundary, a magnified crossing, and the distribution by probe radius](sweep.png)

The circle is a set of possible two-coordinate inputs. The two nearly overlapping lines are real learned boundaries at two ages of training. On each line the feature is zero. Walking around the circle produces the two V shapes at the right-hand crossing. The example is the upper median by total crossing fraction among 12,288 traced units. It changes sides on 0.664% of the circle, about 2.39 degrees across both crossings combined.

## An exact error formula

Write u and v for the signed distance of the same input to the old and new lines. Orient the normals to make their dot product nonnegative. The actual new feature is |v|. A cheap approximation keeps the old side and computes v if u ≥ 0 and −v otherwise.

For example, move from u = 0.03 to v = 0.01. The feature changes, but the approximation is exact. Move instead to v = −0.01. The approximation gives −0.01 and the true value is 0.01. The error is 0.02. For a crossing, the entire distance moved is spent first reaching the boundary and then accumulating half the error.

    |v − u| = |u| + error / 2       on a crossing
    error = 0                       on the same side

Therefore movement strictly smaller than the original margin cannot produce any such error. [Four Lean proofs](Sweep.lean) · [Axiom audit](Sweep.log). These claims are pointwise for a single absolute-value feature. There is no guarantee that a small feature error has a small effect on the decoder.

## How much does changing sides contribute?

| Radius | Circle changing sides | Squared approximation error / squared feature change | Same ratio after readout and affine removal |
|---|---:|---:|---:|
| 0.5 | 1.07–1.18% | 3.67–3.96% | 9.50–11.91% |
| 1 | 0.72–0.76% | 2.83–3.50% | 4.38–5.34% |
| 2 | 0.58–0.65% | 2.84–3.58% | 2.85–3.80% |

Each range spans eight means or ratios of pooled sums across 16 starts, two blocks and four variants. The last column passes both changes through the same late readout with late strengths and subtracts each plane's best affine fit. Ratios measure squared error relative to squared motion. They are neither additive variance shares nor percentages of language loss. At radius one the root relative error after readout is roughly 21–23%.

We used the exact lengths of overlapping circular arcs and checked them by sorting all endpoints and classifying each intervening arc. The largest discrepancy was below 2 × 10⁻¹³ of a circle. Energy estimates used 1,024 midpoints. At 2,048 the final column at radius one was 4.38–5.32%. A separate least-squares calculation checked all 128 primary block projections. Three different radii matter because the offsets have a different size relative to each circle.

These probes trace each feature by optimizer index. They do not measure how often real text lands near a boundary. Every result here is descriptive.

[Aggregate measurements](summary.csv) · [Seed measurements](seeds.csv) · [Example coefficients](example.csv) · [Regenerate chart](plot.py) · [Numerical check](check.log)
