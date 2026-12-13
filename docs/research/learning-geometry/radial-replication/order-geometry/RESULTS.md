# Which part of a head’s role changes?

Imagine three attention heads. For each report, hide older context from one head at a time and measure the loss increase. We can ask two distinct questions about the three numbers. How far apart are they? Where does the middle one sit between the extremes?

![A sector for sorted head roles and the two measured contributions to the sensitivity gap](geometry.png)

We used two orderings of the same 128 batches, shown either first or after 512 updates. After the same 384 follow-up updates, early shuffling mattered more. This held even if we let each report choose its own best relabeling. This post hoc analysis asks what remains after giving the relabeling that much freedom.

## An exact two-dimensional picture

Sort each set of three penalties into low, middle and high. Subtract their mean to remove any change shared by all three heads. The point in the diagram has coordinates before rotation

    x = (high − low) / √6
    y = (high + low − 2 middle) / √18.

The point’s distance from zero equals the root mean square of the centered penalties. Because the middle value must lie between the other two, the angle lies between −30 and +30 degrees. The diagram rotates this sector 30 degrees. If the points from the two orderings have radii r and s and angle difference θ, their squared distance is

    (r − s)² + 4rs sin²(θ/2).

The first term measures the change in spread. The second measures the contribution of changing the spacing at those radii. The orange arc illustrates angle, not the length of the second term. When either radius is zero the angular term vanishes. Sorting keeps the comparison independent of head names.

## How large was each contribution?

The table compares mean squared changes for the early shuffle minus the later shuffle, in squared millinats per target. The percentages are ratios of aggregate differences. They describe this experiment, not a general property of attention.

| Scorer | Spread | Shape | Spread share | Spread minus shape, adjusted interval |
|---|---:|---:|---:|---:|
| Dot | 227.86 | 76.40 | 74.89% | 151.46 [46.70, 439.96] |
| Radial | 209.17 | 66.25 | 75.95% | 142.92 [53.04, 330.29] |

Spread and shape both contributed positively in all 12 starts for each scorer. Including the change shared by all three heads lowers the spread share to 55.39% and 56.52%, respectively. The narrow sector limits how far angles can vary. These results cannot establish an intrinsic preference for learning through scale.

## Were ordinary predictions affected too?

Yes. Without any head intervention we compared the average loss on each report across the two orders. These root mean squared differences are in millinats per target. A larger difference means greater sensitivity, with no preferred direction.

| Scorer | Earlier, immediate | Later, immediate | Earlier, after 384 | Later, after 384 |
|---|---:|---:|---:|---:|
| Dot | 34.97 | 43.90 | 34.92 | 5.14 |
| Radial | 33.48 | 43.34 | 33.17 | 5.43 |

The earlier gap stayed roughly level while the later gap shrank. Both raw and calibrated loss show the reversal. We tested the two horizons separately. We have no evidence here that any particular order improves quality or that changes in head roles caused the prediction differences.

## Scope

The same 96 fits and 1,024 previously examined PNNL reports underlie all results. The 50,000 paired bootstrap draws crossed 12 starts with reports and used a single family of 24 comparisons. The follow-up was motivated by observed results. Independent planar calculations reproduced 98,304 report comparisons and all 48 interval endpoints.

[Design](PLAN.md) · [Effects and intervals in squared nats](scores.csv) · [Independent verification](independent.log)
