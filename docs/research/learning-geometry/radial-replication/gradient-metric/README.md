# Does the transfer gain survive confidence controls?

At equal parameter length, the update averaged over target pairings beat global temperature scaling. At equal KL cost on calibration text, temperature scaling won on both sets of windows for both decoders. Removing three confidence directions in Fisher geometry left an update that increased cross-source loss. Neither decoder passed the training criterion.

![One-step loss savings at equal parameter length and at equal probability change on calibration data](metric.png)

## The comparison that reversed

The [previous experiment](../gradient-parts/README.md) compared two ways to update a frozen decoder’s vocabulary layer. Keeping each token paired with its own context helped most within a source. Averaging gradients across all target assignments helped more across sources. We asked whether the second update offered anything beyond a simple adjustment of confidence.

On slice A for dot attention, the averaged direction U saved **0.424** millinats per target compared with **0.160** for global softening T. Both steps moved the parameters by 0.01. But U spent about **252 times the KL cost** on donor calibration windows, measured by the ratio of the mean costs. The two steps had very different effects on output probabilities.

Matching calibration KL reversed their order. U saved **0.118** and T saved **0.582** millinats per target. The paired U minus T difference went from +0.265 [0.157, 0.368] to −0.465 [−0.527, −0.409]. The other three model and slice combinations gave the same reversal. U still beat the correctly paired gradient F under both budgets. Comparing only with F would have missed the stronger control.

The calibration budget was fixed on separate windows from the donor source. On other sources the realized KL differed. In this example U used 0.576 millionths of a nat per target and T used 1.003. The experiment therefore answers what transfers at equal cost on the donor calibration text. It leaves equal cost on the target distribution open.

## Step size and direction are separate decisions

For U and T only the step size changed between comparisons. For the residual R, we also changed which directions count as orthogonal. In the dot slice A example, the three controls accounted for 3.4% of U’s squared Euclidean length and 53.9% of its squared Fisher length, averaged across fit and donor combinations. Removing the controls in Fisher geometry raised loss by 0.177 millinats per target (adjusted interval for the increase 0.144 to 0.214).

To isolate these two decisions we recovered the directional derivative by adding the measured KL cost back to each saving. We then scaled each derivative to both budgets. These are exploratory first-order calculations. The Fisher column uses a local quadratic approximation.

| Residual construction, dot slice A | Same parameter length | Same quadratic KL |
|---|---:|---:|
| Euclidean projection | +0.412 | +0.112 |
| Fisher projection | −0.035 | −0.176 |

A positive rescaling cannot reverse a single slope. Across all four model and slice combinations, the mean residual slope changed sign with the projection under either normalization. The [crossed calculation](separate.csv) distinguishes the change in direction from the step size.

## Why we stopped here

The Fisher residual improved the gap between true and shifted targets but increased next-token loss. Global softening reduced that gap while improving loss. A more confident separation of paired from shuffled tokens need not improve ordinary predictions. None of the direct radial versus dot interactions cleared the adjusted comparison. We did not advance the residual to training.

These are small, temporary changes to the final vocabulary layer. This evidence cannot show whether a new optimizer would improve pretraining, or whether every effect of averaging can be attributed to calibration.

## What does an equally large update mean?

Two vocabulary-layer updates can have equal length in parameter space yet change the next-token probabilities by very different amounts. We ran both comparisons. The first fixes the combined Euclidean length of weight and bias changes at 0.01. The second matches mean KL divergence from the original distribution to the changed distribution at one millionth of a nat per position, measured on separate donor calibration windows. This is a small local perturbation. Different sources may respond differently to the same intervention.

Start with the [previous experiment’s averaged gradient](../gradient-parts/README.md). We average gradients over all assignments of target tokens to contexts within a prediction position, then normalize the resulting direction. This preserves the relationship between the original predictions and their contexts. We compare it with these alternatives.

| Code | Intervention |
|---|---|
| F | Keep the original supervision, pairing each token with its own context. |
| U | Average over all pairings before taking the step. |
| T | Shrink the vocabulary matrix and bias together. This is equivalent to increasing the softmax temperature. |
| B | Keep only the bias coordinates of U. |
| C | Shrink the logits about their mean on the donor examples. Each token’s mean logit on those examples stays fixed. |
| P | Project U onto the span of T, B and C. |
| R | Subtract P from U, then give the remainder its own full step. |

Removing the span of three controls rules out those linear directions under the chosen metric. It cannot rule out every way of changing confidence. We also subtract each control separately. The corresponding noT, noB and noC results are in the [full scores](scores.csv).

## From a local approximation to an actual probability change

Let $d$ be a proposed logit change and $p$ the old next-token probabilities. The KL cost is $\log E_p[e^d] - E_p[d]$. Its second-order approximation is half the variance of $d$ under $p$. Averaging this variance over donor calibration contexts gives the squared Fisher length. We use that geometry for the second projection and to initialize the step size, then rescale using the actual KL cost. The [worked example and Lean proof](proof.md) explain why a common shift of every logit has zero length in this metric.

Both the joint projection and the remainder are rescaled after projection. Their reported savings therefore need not sum to U’s saving. The [geometry table](geometry.csv) gives the energy fraction before rescaling in the chosen metric, the final parameter length, quadratic estimate and measured calibration KL in nats. The scores table gives held KL in millinats, the reversed step, actual group and conditional loss changes, and the improvement in correct-token log probability minus the improvement for cyclically reassigned tokens. This last comparison is a limited test of using context. It cannot establish factual reasoning.

## Test design

We used the same 18 frozen decoders at 2,048 updates on five previously examined sources. The two slices use separate windows from the same sources. Each donor supplies 128 gradient windows and 128 disjoint calibration windows. Each evaluation source supplies 256 separate windows. Eight positions per window are identical across all methods. The assigned positions yielded no rare targets in some sources. The rare group still contributes to loss through its predicted probability.

The primary average uses the twenty ordered pairs with different donor and evaluation sources. Each of 180,000 paired draws resamples nine starts and eight blocks of evaluation windows per target. We preserve the same evaluation draws across donors, architectures and interventions. The intervals condition on the sources, donor windows and calibration data. Two-sided percentile intervals use a Bonferroni adjustment over 104 tests. A win requires a positive lower bound and at least eight favorable starts. The reverse defines a loss.

[Protocol and advancement criteria](PLAN.md) · [All contrasts](tests.csv) · [Independent checks](independent.log). Reproduction requires the private checkpoint and source archives.

## Cross-source savings

Millinats per target. Positive means lower loss. The final column gives the change in the correct versus shifted log probability gap for R.

| Metric | Decoder | Slice | F | U | T | B | C | P | R | R context gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean | dot | A | +0.1861 | +0.4243 | +0.1596 | +0.0169 | +0.0366 | +0.1498 | +0.4043 | -1.9155 |
| Euclidean | dot | B | +0.1381 | +0.3647 | +0.1656 | +0.0058 | +0.0386 | +0.1514 | +0.3431 | -1.9229 |
| Euclidean | radial | A | +0.1704 | +0.4108 | +0.1561 | +0.0154 | +0.0356 | +0.1461 | +0.3912 | -1.9485 |
| Euclidean | radial | B | +0.1284 | +0.3545 | +0.1624 | +0.0047 | +0.0377 | +0.1481 | +0.3333 | -1.9461 |
| Fisher | dot | A | +0.0675 | +0.1176 | +0.5822 | +0.0452 | +0.4497 | +0.3359 | -0.1775 | +0.5101 |
| Fisher | dot | B | +0.0505 | +0.1052 | +0.6053 | +0.0112 | +0.4783 | +0.4065 | -0.2068 | +0.4882 |
| Fisher | radial | A | +0.0630 | +0.1160 | +0.5698 | +0.0422 | +0.4369 | +0.3345 | -0.1748 | +0.5044 |
| Fisher | radial | B | +0.0466 | +0.1036 | +0.5944 | +0.0082 | +0.4679 | +0.3987 | -0.2016 | +0.4742 |
