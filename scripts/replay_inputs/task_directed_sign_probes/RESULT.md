# E709 · Which comparisons reduce uncertainty about a declared write?

At identical physical exposures, selecting three crossed comparisons
adaptively for a declared task cuts the worst-case range of its held score
contrast from \(5/6\) to \(7/12\), an exact reduction of \(1/4\). The
uniform-area mean task width falls from \(19/24\) to \(439/768\).
For the corresponding group-indicator softmax write, the rigorously
enclosed worst probability width falls from 0.205030 to 0.143281,
rounded here. The comparison is over the entire two-dimensional prior
away from probe ties.

| Policy | Terminal cells | Mean / worst area | Mean / worst task width | Mean / worst nuisance width | Mean / worst transfer width |
| --- | ---: | --- | --- | --- | --- |
| Default | 1 | 4 / 4 | 2 / 2 | 2 / 2 | 2 / 2 |
| Static whole | 6 | 11/16 / 3/4 | 19/24 / 5/6 | 43/48 / 11/12 | 43/48 / 11/12 |
| Static task | 6 | 11/16 / 3/4 | 19/24 / 5/6 | 43/48 / 11/12 | 43/48 / 11/12 |
| Adaptive whole | 8 | 1/2 / 1/2 | 5/6 / 5/6 | 17/12 / 17/12 | 17/12 / 17/12 |
| Adaptive task | 8 | 569/1024 / 3/4 | 439/768 / 7/12 | 141/128 / 17/12 | 299/384 / 11/12 |

All 3,276 static schedules were searched. The two static optimizers
select the same probes with the frozen tie rule. Thus the improvement
in worst task width also holds when comparing the exact static and
adaptive optima for the task objective. In the adaptive comparison,
whole-parameter area can be reduced to \(1/2\), while the registered
area-only policy's task width stays \(5/6\). That selected policy uses
the smallest IDs among area ties and cuts in one coordinate throughout.
This result concerns the registered area rule, and makes no assertion
about the task widths of other area-optimal policies. Task-directed
adaptation trades off the nuisance readout, whose worst width grows
from \(11/12\) to \(17/12\). It preserves the sibling transfer worst
width \(11/12\) and improves its mean.

## Exact source and independent checks

The square prior and complete symmetric probe menu partition the prior
into 128 positive-area arrangement cells. The program checks one strict
representative per cell, all 56 comparisons per policy and world, and
identical exposure of all 112 physical keys with their own base scores
and group loadings. Every active policy crosses exactly three distinct
gadgets, each with two copies of its comparison sign. Adaptation sees
earlier signs and the declared task direction. The direction is design
metadata; it exposes no latent score or held answer.

The second implementation reconstructs the arrangement from exact line
intersections and incident sectors, then independently searches static
and adaptive policies with integer cell masks. Exact signed half-plane
intersections certify both support endpoints and the attaining vertices
for all 87 policy-leaf readout intervals. The verifier also checks 348
near-endpoint witnesses against the complete observed path. Convex
mixtures of a support vertex with a strict interior point give
arbitrarily close admissible values. The logistic images use two
separate outward rational Taylor bounds.

The high-gap held probe takes the score gap \(h^\top\theta-2\), whose
full prior range is \([-3,-1]\). Its winning group is fixed even while
its indicator write has an interval of possible magnitudes. This is a
generated information-design experiment on a fixed score family. Its
means integrate the declared uniform-area prior and have no sampling
uncertainty. Its worst case covers every nonempty arrangement cell.
