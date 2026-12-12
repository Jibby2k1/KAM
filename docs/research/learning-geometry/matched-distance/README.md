# Does the direction still matter at the same output distance?

**The mean difference survived. The stronger reliability test failed.** On three previously examined text sources, changing one encoding-related coordinate hurt radial attention more than dot attention relative to controls at matched output divergence. One training initialization reversed the contrast on two sources. The matching procedure also excluded more positions than allowed by the decision rule.

[Try the three-outcome example](https://www.raulv.dev/KAM/results.html#distance-lab) · [Methods and decision rule](METHODS.md) · [Aggregate results](results.json)

![Three measures of sensitivity](../../../demo/distance.png)

**Selection correction.** The initial screen counted changes up to and including the target. All 16 extra positions failed both filters. Matched and local scores stand. Coverage and unfiltered estimates below use the original screen. [Strict replay, new initializations and control analysis](STARTS.md).

## What was compared?

The [previous study](../policy-exchange/README.md) exchanged a coordinate in the input to the second block's query. The coordinate separates two ways of attaching spaces to words. Changing it by a fixed amount can move the two models' forecasts by different amounts. This time, each retained comparison required the same output KL divergence within 1% for all 24 changes at the prefix. The matching used no next-token label. Keys, values and the residual stream stayed fixed.

For each model, take the loss after the exchange and subtract the average loss after moving along four orthogonal directions. A positive value means the exchange did more damage than the controls. Subtract the dot result from the radial result. This difference measures **relative sensitivity**, not which model predicts better.

## The paired result

All loss contrasts are millinats per retained token. Brackets show nominal 95% paired group bootstrap intervals conditional on nine fits. Coverage is the minimum over fits. The last column counts fits with a positive radial-minus-dot contrast.

| Source | Minimum coverage | Dot | Radial | Radial minus dot | Positive |
|---|---:|---:|---:|---:|---:|
| C4 | 72.0% | +0.099 [+0.088, +0.109] | +0.505 [+0.490, +0.521] | +0.407 [+0.391, +0.422] | 8 / 9 |
| arXiv | 74.9% | +0.053 [+0.042, +0.064] | +0.598 [+0.584, +0.613] | +0.545 [+0.530, +0.562] | 7 / 9 |
| PubMed | 77.2% | -0.003 [-0.016, +0.009] | +0.559 [+0.542, +0.576] | +0.562 [+0.544, +0.580] | 7 / 9 |

All three source means were positive. Yet averaging over assignments for seed 8713 gave +0.121 on C4, −0.038 on arXiv and −0.060 on PubMed. Removing seed 8711 lowered the source means to +0.115, +0.067 and +0.062. Resampling documents does not measure uncertainty over future initializations.

The matching target for each prefix was the smallest available endpoint KL across the 24 changes, capped at 0.0005 nats. Achieved mean divergence was about 0.0000060–0.0000072 nats by source. The test required at least 90% coverage in every fit. Across 235,692 paired positions and nine fits, 358,998 fit-position pairs fell below the minimum divergence of 10⁻⁷ nats. Another 504 failed numerical matching. The nearest available endpoint, rather than the bisection accuracy, accounted for almost all exclusions. Neither a looser threshold nor a different subset was substituted for the original test.

The separate local calculation retained all but 16 of 235,692 positions per fit. It found positive mean radial-minus-dot contrasts of 0.110, 0.128 and 0.115 in standardized units. Seed 8713 still reversed on arXiv and PubMed. The numerical threshold alone cannot explain the seed sensitivity.

## Two ways to match a change

Let p be the native distribution and q the distribution after intervention. The forward divergence KL(p || q) is the extra loss the original forecast expects to incur if its own probabilities describe the targets. It is not the actual loss change on the observed token. Two interventions can have the same divergence and move the correct answer in opposite directions.

We also take a derivative without choosing a finite distance. Suppose the native logits are z and their derivative along the query intervention is v. Differentiating the negative log probability of target y gives

    g(y) = Σᵢ p(i) v(i) − v(y).

Its expected square under p is the directional Fisher information. Divide by its square root to measure the derivative per unit Fisher length. Adding a constant to every logit derivative cannot change this ratio. A positive rescaling cancels too.

For example, a fair two-outcome forecast has p = (½, ½). For v = (2, 0), g = (−1, 1). Reversing v reverses which outcome gains. Both directions have unit Fisher length. Their divergence from the original forecast is also identical at equal finite steps by symmetry.

[Lean](Fisher.lean) verifies the algebra of centering, mean zero, unit second moment and positive scale invariance under the stated normalization. The proof assumes a nonzero scale for unit energy. It does not establish the empirical findings or differentiate the neural network. We computed the actual logit derivatives by forward-mode automatic differentiation and checked the calculation against double-precision central differences on a controlled fixture.

## How much did selecting positions matter?

The full-strength endpoint comparison uses the same hidden displacement norm within each model. For the matched calculation we shrink each path separately, often substantially. The table reports radial minus dot excess over control in millinats per token. The last column estimates the matched loss change using the native logit derivative, scaled by the square root of twice the achieved KL, plus the KL cost. It is a local approximation to the network's response.

| Source | Full strength, all | Full strength, retained | Matched | Local estimate on retained |
|---|---:|---:|---:|---:|
| C4 | 3.923 | 4.216 | 0.407 | 0.408 |
| arXiv | 4.268 | 5.420 | 0.545 | 0.557 |
| PubMed | 4.959 | 6.177 | 0.562 | 0.576 |

Filtering alone increased the original contrast. Matching the output change reduced it substantially on those same positions. All four individual controls gave positive mean matched contrasts on each source. These secondary checks do not repair the coverage or initialization failures.

The independent raw-array audit reproduced the 27 fit-by-source group summaries and gating masks. Aggregates are available for [selection and controls](secondary.json) and [seed sensitivity](sensitivity.json). Run `python3 check.py` for consistency checks and `python3 plot.py` with NumPy and Matplotlib to reproduce the figure. See the [decision protocol](METHODS.md) and [Lean audit](Fisher.audit).
