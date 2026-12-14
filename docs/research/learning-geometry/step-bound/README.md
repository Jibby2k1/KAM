# How far can we trust an update?

A correction can point the right way and still hurt. On abstracts the step chosen by direct calibration earned **4.515** millinats per target from alignment with errors and spent **2.290** changing the probabilities. On books it earned **1.825** and spent **2.482**. It went from a saving to a loss. The larger observed change was in alignment. The uncertainty in the difference between these two changes still includes zero.

This exploratory follow-up to the [fixed predictor](../binary-step/README.md) uses the same training-frequency scores and two versions of the nine-feature helper at 512 updates. Only the odds of a token being new to the prefix change. Within each group the token probabilities keep their relative proportions. This makes the binary loss change exactly the full token loss change. No decoder was trained here.

## Deriving the step

Write z for the original helper's log odds, d for the change to the centered, intercept-scaled helper and y for the binary outcome. For step t, p = sigmoid(z) and q = sigmoid(z+td). Subtracting the two binary log losses gives

    saving = t G − mean KL(Bernoulli(p) || Bernoulli(q))
    G = mean((y−p)d)

The second derivative of log loss in the log odds is q(1−q), at most 1/4. Integrating that bound twice gives saving ≥ tG − t²V/8 with V = mean(d²). Maximizing this guarantee on [0,1] gives clipped 4G/V for V positive. **The guarantee uses the same examples as the averages.** Transfer can change both terms.

## Which step traveled?

We fit one scalar per training order on 128 shuffled abstracts and froze it before evaluating the remaining 128 abstracts and 256 book windows. Both panels had been opened in earlier work. Each window has 150 targets. Positive values are millinats saved per target against the original helper.

| Rule | Mean step | Abstracts | Books |
|---|---:|---:|---:|
| Full correction | 1 | −0.387 | −6.88 |
| Direct calibration | 0.470 | +2.225 | −0.658 |
| Local Fisher curvature | 0.450 | +2.221 | −0.532 |
| Worst-case curvature | 0.253 | +1.758 | +0.250 |
| Exact KL limit | 0.462 | +2.225 | −0.612 |

The Fisher rule replaces V/4 with mean(p(1−p)d²). The KL limit takes the largest step with calibration KL at most tG/2 for positive G. Direct calibration minimizes scalar loss. We also matched random directions to each candidate's calibration KL.

Neither curvature bound nor KL limit passed. We required positive simultaneous lower bounds and at least 13 of 16 favorable orders against all three controls on both panels, plus 0.1 millinats over direct calibration on each. For the curvature rule all 16 orders beat the original helper on both panels, yet the book interval was [−0.847, +1.427]. The abstract interval was [+0.276, +3.377]. Neither candidate reliably beat its random control. Intervals cross 50,000 paired draws of orders and windows with Bonferroni adjustment over 12 contrasts, conditional on calibration and the sampled material.

## What if the reading mix changes?

![Savings as the weighting of windows changes](sensitivity.png)

Average over orders first. Only 94 of 256 book windows improved under the curvature rule. Let v be each window's saving and u the uniform weights. Among distributions that erase a positive mean, the closest in KL to u has weights r proportional to exp(−λv) with mean zero. For any competing weights w,

    KL(w || u) − KL(r || u) = KL(w || r) − λ mean_w(v) ≥ 0.

The books reach zero at KL 0.000790 nats, versus 0.04784 on abstracts. The book solution redistributes 1.56% of weight, measured by half the sum of absolute weight changes. This minimizes KL, a different objective from minimizing weight moved. It is a sensitivity calculation on fixed observations, with no probability assigned to future shifts. Independent constrained optimization checked the tilt.

[Token metrics](metrics.csv) · [All comparisons](gates.csv) · [Zero crossings](radius.csv) · [Plot data](sensitivity.csv). For negative starting values the crossing measures a reversal toward zero.

[Curvature proof](Bound.lean) · [Audit](Bound.log) · [Tilt proof](Radius.lean) · [Audit](Radius.log). Lean 4.23 and Mathlib. The tilt result assumes a positive normalized tilt satisfying the mean condition. The numerical root and empirical outcomes are checked separately.
