# The right destination can give a weak learning signal

Suppose a token occurs 75% of the time. Blending predictions with a fair coin before scoring rewards the neural model for saying 100%. If we blend the labels with the same coin, the target becomes 62.5%. To hit that number, the neural component must say 75%. The [population proof](proof/README.md) extends this example to a finite vocabulary.

In training, that correction still lost to ordinary log loss. We smoothed predictions and targets equally with a uniform distribution over 2,046 tokens and doubled the resulting loss to preserve the coefficient on the observed token. The hybrid averaged that rule with ordinary cross entropy. Both scorers used a three-position attention window and the same four training passes. The separate deployment blend averaged probabilities with a fitted count model.

![Excess loss against ordinary training](proper.png)

| Training rule | Dot perplexity | Radial perplexity | Dot with counts | Radial with counts |
|---|---:|---:|---:|---:|
| Ordinary | 156.54 | 156.54 | 123.89 | 123.56 |
| Half ordinary | 161.68 | 161.43 | 125.06 | 124.66 |
| Smoothed | 178.11 | 177.13 | 128.15 | 127.58 |

The smoothed rule raised standalone loss by 129.08 [116.62, 140.09] millinats for dot and 123.56 [111.82, 134.67] for radial. The hybrid penalty was 32.31 [28.01, 37.36] and 30.75 [25.59, 35.74]. Both alternatives lost on loss and log rank in both deployments. The standalone radial hybrid did increase first-choice accuracy by 0.079 percentage points [0.002, 0.154]. No other accuracy comparison passed. The test required both loss and rank improvement.

## Why might this happen?

At the correct distribution, smoothing reduces local curvature most for targets much rarer than the reference. And when the model is confidently wrong, the smoothed gradient on the correct token can approach zero. This is compatible with the observed training cost. These measurements alone cannot attribute the cost to that mechanism.

![Gradient against a fixed count predictor](geometry/geometry.png)

This second figure uses a **fixed probability table** as a numerical illustration. Among 19,200 development targets, 250 had probability below 1% of uniform. In this group the median target logit gradient retained just 0.079% of its ordinary magnitude. The median cosine of the full gradient with its ordinary counterpart was 0.402. These are separate from the neural training results. [Table](geometry/geometry.csv) · [Calculation](geometry/geometry.py)

There is a limit to undoing the distortion. At each prediction, **exactly inverting the transformed gradient returns the ordinary log-loss gradient**. The [worked derivation and 20 Lean checks](geometry/proof/README.md) show the inverse, its assumptions and how it can amplify noise. The maximum absolute reconstruction error on the table was 3.34 × 10⁻¹⁶ or less. This result applies before aggregating parameter gradients or taking an optimizer step.

## Checks and scope

The opened panel contains 1,024 RFC abstracts and 153,600 targets per fit. Six starts crossed with four orders per scorer yielded 96 new fits and 48 archived controls. The 24 L4 jobs took 8,487 total GPU seconds. We used 50,000 paired bootstrap draws over starts, orders and documents, adjusting across 36 comparisons. These data cannot establish a general effect across model sizes or sources.

The initial replay rejected a change in the scheduling script. We preserved that check and added a separate verifier that accepts only removal of one account and the corresponding exclusion assertion. It checked the sealed files and every job account. Model code, outcomes and decision rules stayed frozen. Independent resampling of the component scores reproduced all 72 interval endpoints within 3 × 10⁻¹⁵. Raw training and document-level receipts are outside this aggregate release.

[Design](PLAN.md) · [Scores](scores.csv) · [Adjusted intervals](tests.csv) · [Decisions](decision.log) · [Audit](audit_gradient.log)
