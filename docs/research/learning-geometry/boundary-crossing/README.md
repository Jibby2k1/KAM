# One crossing per hundred features reaches most tokens

Take the same query inside a trained language model. Does it sit on the same side of a learned line at updates 128 and 512? In these samples **0.925–1.067% of individual features** changed sides. Yet **59.09–64.22% of token positions** encountered at least one crossing in a block. Both statements describe the same measurements. Every position encounters 96 features in each block.

![Crossing frequency per feature and token, and the experimental cost of replacing the midpoint response](crossing.png)

The percentages are ranges over 32 combinations of four training variants, two blocks and four samples. Each cell averages 16 starts. We evaluated both lines on the same late query. We did not track the token's entire path through changing hidden states. A line may move back and forth between snapshots. The [earlier circle measurements](../curve-sweep/) used artificial inputs.

## What happens at a crossing?

Let u and v be signed distances from the same input to the early and late lines. Align their unit normals so they point in similar directions. Compare two ways to interpolate the absolute-value responses.

    Mixture   = (|u| + |v|) / 2
    Midpoint  = |(u + v) / 2|
    Gap       = Mixture − Midpoint

If both distances have the same sign, the gap is zero. If the line passes the input, the gap is the smaller absolute distance. For +0.20 and −0.10 the two predictions for this feature are 0.15 and 0.05. The gap is 0.10. We leave the interpolated normal unnormalized so the two formulas agree off the crossings. [Four Lean proofs](Crossing.lean) · [Axiom audit](Crossing.log) · [Try the slider](https://www.raulv.dev/KAM/results.html#boundary-crossing)

The intervention is local to the crossing features at a block's input. A change in block one can propagate into block two and affect other positions. We keep the late output weights, strengths and centering constants. The root mean square query correction difference between midpoint and mixture was only 4.11–5.81% of that between the two endpoint line settings. This experiment isolates a particular nonlinear component of interpolation. It does not measure the entire benefit of learning a boundary.

## Did this difference help the next prediction?

All 16 point estimates favored the midpoint over the mixture with both blocks changed. **None passed the registered individual tests.** No single-block, randomized control or affine-adjusted comparison passed either. On Reuters with random perpendicular orientation and original training, the midpoint saved 0.153 [−0.199, 0.528] millionths of a nat per target. Twelve of 16 starts favored it.

The full line change told a different story. Keeping the later lines in place instead of restoring the earlier ones helped in five of eight familiar comparisons. Earlier lines did better in three of four Europe PMC variants. None of the Kubernetes variants cleared the test. This comparison includes changes that occur even when an input stays on the same side. It also retains affine changes removed in the [earlier exchange study](../curve-exchange/).

## Exploratory check after seeing the signs

The 16 estimates share data and training starts. We averaged the variants within each start and window and gave each sample equal weight. We resampled starts jointly across all four samples. These comparisons were chosen after opening the results and cannot replace the registered tests.

| Comparator minus midpoint | Millionths of a nat saved per target | Adjusted 95% interval | Positive starts |
|---|---:|---:|---:|
| Mixture | 0.212 | 0.079 to 0.347 | 13/16 |
| Randomly signed changes | 0.256 | 0.088 to 0.432 | 15/16 |
| Relocated changes | 0.224 | 0.073 to 0.380 | 14/16 |
| Mixture after matching both affine fits | 0.039 | −0.056 to 0.128 | 11/16 |

Matching the affine response means fitting each intervention back to the late linear map plus an intercept on 256 native training windows. The adjusted comparison is uncertain. It cannot show that an affine component explains the original estimate. Even the unadjusted pooled saving would lower perplexity by only about **0.000021%**.

The fifth exploratory comparison measured whether the earlier-minus-later endpoint cost differed between the two familiar and two external samples. Its difference was +35.61 [23.72, 47.77] millionths of a nat, positive for all 16 starts. Which text we measured mattered more here than the small midpoint effect. These four samples do not represent a population of domains.

## Controls and audit

We used the same sign for both coordinates of a plane in the sign control. For relocation we moved each changed output vector to an inactive plane near a boundary in the same head at the same position. Every native head and position allowed a match. Relocation retained all measured squared change there. Equal query magnitudes do not imply equal changes to attention scores. We tested prefix invariance on CPU and verified the analytic midpoint formula against direct evaluation.

The samples contain 512 Reuters windows, 512 BillSum windows, 256 Europe PMC windows grouped by six journals and 100 Kubernetes windows in 82 groups. All were previously examined. Windows can share language. We crossed draws of 16 paired starts with draws of source groups or familiar windows, using 100,000 resamples. The original 192 tests use simultaneous 95% Bonferroni intervals and require at least 13 agreeing starts. The five exploratory contrasts have a separate adjustment. Independent computations checked all original scores and intervals and both computations of each pooled draw agreed.

All 25 HPG L4 allocations finished on Joel Harley (15) and SPS (10), totaling 2,317 GPU-seconds. The saved observation arrays contained a second pass from legacy block checks. We documented a reader correction before pilot scores, preserved both passes and checked first-block duplication. Only the first, native pass enters the rates above. The corrected reader verified the same pilot before further submissions. All 32 bundles reproduced prior training and evaluation arrays except timing. We checked restoration and scored new comparisons by reducing FP32 model logits in double precision.

[Geometry](geometry.csv) · [Registered tests](gates.csv) · [Exploratory checks](explore.csv) · [Loss, perplexity and accuracy](metrics.csv) · [Figure code](plot.py)

CSV losses are nats per target. ON and OC are random perpendicular starts with original and centered training. PN and PC are diagonal starts. In the tests, both, first and last compare mixture with midpoint. Sign and near denote matched edits, with 1 and 2 for single blocks. Projected matches affine responses, early compares endpoints and extra subtracts both single-block savings from joint savings. In the exploratory file early denotes the difference between sample groups.
