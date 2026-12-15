# The models bent the axes. Did they need to?

**The two directions learned to move away from a right angle. Keeping them perpendicular throughout training stayed within our practical tolerance in all 16 comparisons.** That result separates a visible geometric change from the model’s dependence on it.

![Training credit and cost of keeping directions perpendicular](rotation.png)

## Most of the familiar gain came from length

A small decoder could stretch two arrows, turn them together, or change their angle relative to each other. Starting with all three freedoms disabled, we added them back in all six orders and measured which changes helped predict the next token. On Reuters the mean gain from releasing all three was 0.0770 millinats per target. Length received 0.0610 of that gain, or 79.2%. On BillSum it received 0.0589 of 0.0740, or 79.6%. These percentages divide the sums across variants. They describe the gain from learning the input projections while the other weights keep learning, **not** a percentage of overall language model performance.

Length received more credit than either angular change separately in seven of eight familiar comparisons. One centered random BillSum condition missed the decision rule, so the broad eight-of-eight claim fails. No training credit comparison passed on Europe PMC or Kubernetes.

| Sample | Mean length credit | Common turn | Change in separation | Range covering all four adjusted intervals for keeping 90° |
|---|---:|---:|---:|---:|
| Europe PMC | +0.01994 | +0.00053 | +0.00678 | [−0.0281, +0.0430] |
| Kubernetes | −0.00283 | −0.00048 | −0.00239 | [−0.0558, +0.0546] |
| Reuters | +0.06102 | +0.00581 | +0.01021 | [−0.0121, +0.0290] |
| BillSum | +0.05891 | +0.00356 | +0.01153 | [−0.0059, +0.0312] |

All values are millinats per target. The last column covers the four individual intervals with outward rounding. It is not a pooled confidence interval. The tolerance was ±0.1, about ±0.01% perplexity. This result applies to separation with common rotation still permitted.

## Learning a scale and keeping it are different decisions

After full training we restored the original lengths while leaving the directions and output weights as learned. Loss **fell** by 0.097–0.157 millinats on Europe PMC and 0.187–0.267 on Kubernetes. Three of four and four of four comparisons passed respectively. On Kubernetes with random uncentered directions all 16 starts agreed, saving 0.2465 [0.1554, 0.3445] millinats per token, about 0.025% perplexity. No familiar length restoration cleared the directional rule. That does not establish absence of harm.

Training with lengths fixed from the beginning did not show the same external benefit. The result is compatible with a useful training parameterization and a final scale that fits the training domains too closely. Other explanations include ordinary confidence calibration. These are small effects on previously examined data. This comparison does not establish generalization or a win over dot attention.

## What did we allow each model to learn?

Picture two perpendicular arrows in a plane. Each selects a direction to measure before applying an absolute value. We gave training three independent permissions.

1. **Length** lets either arrow stretch.
2. **Rotation** lets both arrows turn together.
3. **Separation** lets one turn clockwise while the other turns counterclockwise.

For example, if one turns 12° and the other 4° in the same direction, their common rotation is 8° and their opposite turns are +4° and −4°. Keeping rotation alone brings the arrows back to a right angle. Removing rotation alone changes their separation by the same 8° as the original proposal.

We applied these rules to the proposed input rows after clipping gradients and taking each AdamW step. The optimizer retained its moments. The offset stayed zero. The decoder, the weights combining the bends and earlier projections could still adapt. We kept the initial feature means fixed in centered models. In uncentered models a positive change in row length can be absorbed into the corresponding output column exactly by homogeneity of absolute value. A length benefit during training can therefore reflect how the parameters learn even if the set of available functions stays the same. [Update rule](polar.py) · [CPU checks](fixture.py)

Each of the eight combinations was trained for 512 steps at 16 paired starts with random perpendicular or diagonal initial directions, with or without centering. That gives 512 trained paths. We also projected the unconstrained endpoints into the seven constrained versions with no further training, giving 448 immediate edits. The two endpoint controls reproduced the [previous experiment](../offsets/README.md), including optimizer states. The [four-corner test](../angles/README.md) establishes a local representational difference. Here the outcome is next-token loss on the same opened samples.

## How to read the scores

The three digits represent length, rotation and separation, in that order. A 1 permits learning. Thus 110 keeps both lengths and common rotation trainable while holding the two directions perpendicular. Loss A minus B is positive when B predicts better. Edit contrasts change the final parameters only. For a credit estimate, release the three constraints in each of six possible orders. Credit each release with the reduction in loss at that point, then average over orders. These three numbers add to the total gain from 000 to 111. They allocate interactions by convention and do not measure the amount of information stored in a parameter.

We required at least 13 of 16 paired starts in one direction plus a Bonferroni-adjusted 95% interval excluding zero across 256 tests. We drew 100,000 paired bootstrap samples across starts and sampling groups, using six journals for 256 Europe PMC windows, 82 groups for 100 Kubernetes windows and window resampling for 512 examples each of Reuters and BillSum. Journal uncertainty is particularly hard to estimate from six groups. We tested practical equivalence of 110 and 111 separately, requiring every adjusted training interval to fit inside ±0.1 millinat per token. The samples had already been examined. Neither this threshold nor the intervals support a claim about new domains.

[Training and edit scores](means.csv) · [Adjusted contrasts](gates.csv) · [Average credits in millinats](credit.csv) · [Figure script](plot.py)

## Verification

25 L4 jobs completed, 16 on Joel Harley and nine on SPS, totaling 2,148 allocated GPU seconds. A second implementation recomputed all 256 contrasts and intervals, 240 score rows and 16 credit rows. The largest absolute endpoint turn was 10.30°. A separate CPU check of absorbing length into output weights for uncentered models agreed within 3.34 × 10⁻¹⁶ on random probes. Its first test harness supplied 192 inputs for 96 pairs and stopped on a shape error. The corrected harness derives the count from the stored coefficients. This check did not change the training runs or the analysis.
