# Similar reach, different division of work

Imagine training the same starting network four times with the examples in different orders. Which differences among heads survive the shuffle?

In the second layer, dot and radial sent almost the same average share of attention beyond the three most recent positions, 47.40% and 47.36%. The order of examples left a larger imprint on how radial split that attention among heads. Across six starts, the fraction of squared differences among heads shared across orders was **89.8% for dot and 68.9% for radial** at update 2,048. Layer one gave 90.9% and 90.5%.

![Layer two trajectories](paths2.png)

A path represents one training order. The cross marks initialization. Each coordinate compares heads A, B and C within the same model. Horizontal movement separates A from B. Vertical movement separates the first two from C. The average over heads drops out. These axes recover every pairwise difference, so the separation of paths is measurable without choosing a camera angle. Compare orders within each panel. A head labelled A in one column need not play the same role in another.

[Layer one](paths1.png) · [Exact geometric identities and Lean checks](proof/README.md)

## A closer look at the pooled difference

At each start subtract the mean position of the four dots at the end of training. Average the squared lengths of those residuals. Dot's mean was 0.00928 and radial's 0.01925 in squared attention-fraction units. Radial had greater spread in four of six starts. The difference stayed positive after deleting any one start, ranging from 0.00476 to 0.01545. The first two starts contributed heavily. Neither six starts nor deleting one at a time establishes a population difference.

![Shared pattern and alignment over time](order.png)

To ask whether the model is heading toward its own final pattern, subtract the four-order mean separately at every checkpoint, then compare these residuals with their final values. Pool the dot products and squared lengths before computing the cosine. At update 32, second-layer alignment was 0.033 for dot and 0.226 for radial. By update 128 it reached 0.893 and 0.914. Every start had positive alignment by then. The two checkpoints bound what we observed. They cannot date the transition more precisely.

## Does this matter for predictions?

![Head selection and suppression](dependence.png)

For every head we disabled access to older keys and measured how much final next-token loss increased. Differences in attention across training orders tracked differences in this cost. For example, on CORDIS at update 32, the dot model's overall cosine between its head preferences and final costs was 0.826. After subtracting each start's shared pattern it was −0.043. A strong overall association can coexist with almost no correspondence between the deviations specific to each order.

| Source | Scorer | Within-start cosine at 32 | At 128 | At 2,048 |
|---|---|---:|---:|---:|
| PNNL | Dot | −0.060 | 0.664 | 0.783 |
| PNNL | Radial | 0.083 | 0.746 | 0.909 |
| CORDIS | Dot | −0.043 | 0.723 | 0.837 |
| CORDIS | Radial | 0.117 | 0.780 | 0.929 |

This is exploratory. Head masses come from eight fixed development windows. Suppression changes normalization. The same training fits serve both panels. The edit establishes sensitivity to remote access under this intervention. The alignment does not establish that early attention caused that sensitivity, or that one architecture predicts better.

[Analysis plan](PLAN.md) · [Secondary link analysis](LINK.md) · [Geometry](summary.csv) · [Loss and rank](link.csv) · [Independent reconstruction](audit.log)

Run `python audit.py` from this directory with NumPy to check the results against both head tables using pairwise differences. Run `python plot.py` and `python effect.py` with Matplotlib to draw the figures.
