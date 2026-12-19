# What is a shared direction good for?

[Which ending belongs to which passage?](assignment/) · [Can a late correction catch up?](calibration/)

[Explore the angles](https://www.raulv.dev/KAM/axis.html) · [When similar examples mislead](neighbors.md) · [Scorecard](../../BENCHMARKS.md) · [Research tree](../../RESEARCH_TREE.md)

By update 64 the states in a small language model pointed mostly the same way. At update 216 they had spread out again. **The shared direction mattered more for predicting the next token after the states had spread out**, in one specific sense. By then, forcing the amount of that direction to be identical for every prefix hurt predictions on all five panels. Keeping a small table with one value per last visible token recovered nearly the entire measured loss.

![Angles measured in 48 dimensions, followed by separate interventions on one coefficient and the rest of the state](change.svg)

The comparison changes one number just before prediction. The other coordinates and all earlier layers still see the entire prefix. It says little about how much history the whole model needs.

[A direct training experiment](frequency.md) tested what happens when the model starts with token frequencies.

## Measure the shape first

Each prefix ends in a 48-number vector. Subtract its own feature mean, then divide by its length to get a direction $u$. Within a checkpoint and training start, average those directions over 42,672 input positions on 480 fitting hosts. Call that average $m$. Its squared length is the shared fraction because

$$1=\\lVert m\\rVert^2+\\mathbb E\\lVert u-m\\rVert^2.$$

If each vector has a neighbor pointing exactly the opposite way, the mean cancels. If all point the same way, the shared fraction is one. We also measure how many directions explain variation around that mean. For centered covariance $C$, this effective dimension is $(\\mathrm{tr}\\, C)^2/\\mathrm{tr}(C^2)$. Its logarithm is the order-two Rényi entropy of the normalized covariance eigenvalues. It describes how evenly variance is distributed. It cannot tell us how much the model knows about the next token.

| Dot reader | Shared fraction in final block | Median angle to mean | Effective dimension |
|---|---:|---:|---:|
| Initialization | 4.1% | 77.9° | 37.18 |
| Update 64 | 83.4% | 20.3° | 7.52 |
| Update 216 | 15.8% | 65.2° | 10.55 |

The fans show percentiles of angles measured in the full space. Different vectors can have the same angle. The [all-layer table](geometry.csv) also includes update one and a projected-hinge attention model. Few snapshots cannot locate the peak. At 216 the hinge model also had 15.8% and 10.55 effective dimensions.

## Turn the direction into a test

Take a vector pointing partly east and partly north. Removing its eastward part shortens it. Returning it to its old length increases the northward part. If the resulting prediction changes, which operation mattered?

First we compared removing the common direction at fixed radius against two equally large rotations in unrelated directions. Each rotation used a random vector orthogonal to the feature mean direction, the state and the common axis. We averaged the two losses. On Web the excess cost over those controls rose from .15816 to .22707 bits per byte. The absolute removal cost actually **fell** from .42835 to .27980. The control cost fell faster, from .27019 to .05272. After adding a fixed vocabulary offset estimated on fit positions to each edited arm, the excess at 64 was −.04828 and at 216 was +.01505. A single comparison with a rotated control would miss this change.

Then we separated the two operations. Write the centered, scaled state immediately before the final learned gain and bias as $z=s v+p$. Here $v=m/\\lVert m\\rVert$ and $p$ is perpendicular to $v$. Removing the axis at fixed radius gives $p+r$, where $r=(\\lVert z\\rVert/\\lVert p\\rVert-1)p$. After restoring the mean change measured on fitting positions, the edited state is exactly

$$z+\\underbrace{(\\bar s-s)v}_{A}+\\underbrace{r-\\bar r}_{B}.$$

The remaining map to token scores is affine. That lets us change A and B separately. Log loss is nonlinear, so we also measure the interaction. For a concrete example take $z=(3,4)$, $v=(1,0)$, $\\bar s=2$ and $\\bar r=(0,0)$. Removing the axis gives $(0,5)$. Restoring the average gives $(2,5)$. The separate edits give $(2,4)$ and $(3,5)$.

| Cost against intact, bits per 1,000 bytes | Fix coefficient A | Stretch B | Interaction | Use last token for coefficient |
|---|---:|---:|---:|---:|
| Web 64 | +1.92 | +32.48 | +1.58 | −0.06 |
| Web 216 | +53.36 | +4.89 | +1.42 | +0.06 |
| Four sites 64 | −3.70 | +31.28 | +1.68 | −0.09 |
| Four sites 216 | +45.47 | +6.79 | +1.16 | −0.12 |

The technical average weights Godot, OpenTelemetry, Electron and Creative Commons Open Source equally. At 216 the cost of fixing the coefficient rose by 51.44 [47.37, 55.52] on Web and 49.17 [45.79, 52.71] on the technical average relative to 64. The cost of stretching fell by 27.59 and 24.49. These changes come directly from interventions with the original model frozen.

## How much does a single token explain?

Replace the scalar $s$ with its fitting average for the last visible token. Use the global average for a missing token, which occurred at 170 out of 67,927 positions. At 216 the costs were +0.06 [−0.56, +0.72] and −0.12 [−0.76, +0.49] bits per 1,000 bytes. Both intervals include zero. We have strong evidence that the lookup beats the global value. Equivalence to the intact reader remains open.

The last visible token explained 95.7% of this scalar's variance on fitting data. Moving one unit along $v$ changed vocabulary scores in a direction with cosine .873 to centered log token counts. This is a clue about frequency. Token identity is also related to length, spelling and context.

## Evidence and limits

Six paired starts of a two-block causal reader trained on 3,526,144 Web target bytes. We used the joined tokenizer with a single anchor byte and scored every canonical token in each of 3,141 windows of 64 target bytes. All five panels had been examined before. These diagnostics establish neither new-source transfer nor a nonlinear advantage.

Intervals use 30,000 paired resamples of Web hosts or publication days within each site, conditional on the six starts. We adjust separately for [18 rotation comparisons](contrasts.csv) and [30 component comparisons](component-contrasts.csv). A direction needs a magnitude of at least .001 bit per byte, a family-adjusted 95% interval excluding zero, agreement in at least five starts and survival of every single-group deletion. A separate reconstruction for one start matched all 37,692 window hit counts across two checkpoints and six edits, with maximum loss error below 1.14 × 10⁻¹³ bit. Independent reductions recovered all 48 decisions.

* [Rotation costs](sites.csv) and [scores](scores.csv) include sham and restored arms. [Component costs](component-sites.csv), [scores](component-scores.csv) and [scalar geometry](component-geometry.csv) give the second comparison.
* [Corners.lean](Corners.lean) proves the affine intervention identities. [Cells.lean](Cells.lean) explains what a lookup minimizes under squared error. The held log-loss numbers are experimental.
* Run `python3 check.py` for the aggregate checks. With Lean 4.23.0 run `bash proof.sh`, `bash vote/proof.sh` and `bash blend/proof.sh`. These audit 116 distinct statements across this lesson and its companion. Both companion folders include the same 13 averaging lemmas. Raw prefixes, weights and group-level bootstrap inputs are outside this release.
