# Can an optimizer learn the wrong geometry faster?

**Yes, in this controlled example.** A Fisher update fit the noisy labels faster than fixed whitening. Its predictions were worse when the correlation between angle and class reversed. Changing the coordinates of the same six-dimensional model cannot explain this particular gap. Both methods were invariant to all four tested bases.

[Explore the actual training run](https://www.raulv.dev/KAM/results.html#rings) · [Scores](summary.json) · [Lean proof](RingLoss.lean) · [Axioms](RingLoss.audit)

![Training geometry and decision boundaries](geometry.png)

## What the learner sees

Imagine the class usually changes when a point crosses the unit circle. Let t = 2(x² + y² − 1). The probability of the outer class is sigmoid(t log 9). At squared radii 0.5 and 1.5 it is 10% and 90%. Every training set contains 256 points in antipodal pairs. The outer examples concentrate along a randomly chosen line and the inner examples along its perpendicular. Angle is an attractive shortcut even though knowing it adds no information once radius is given.

The model fits a score using the six features 1, x, y, t, x²−y² and 2xy. Replacing them with ordinary Cartesian monomials, dividing t by eight, or rotating the final three coordinates changes the weights needed to express a function. Every basis can still express the exact generating law. Each of 128 independent streams uses the same initial predictions and data across comparisons.

## Equal capacity does not imply equal learning

Scores below are mean expected binary log loss in nats at step 32, evaluated against known probabilities. Lower is better. The first two panels have uniform angles. The new squared radii are 0.8 and 1.2. The reversal rotates the angular clusters by 90 degrees at the original radii. These are synthetic distribution shifts, not language benchmarks.

| Evaluation | SGD | Adam | Whitening | Fisher | Fisher minus whitening, paired interval |
|---|---:|---:|---:|---:|---:|
| Uniform angles | .4303 | .5547 | .3657 | .3971 | +.0315 [.0225, .0419] |
| New radii | .6847 | .7842 | .6497 | .7053 | +.0556 [.0413, .0726] |
| Reversed angles | .5797 | .8780 | .4097 | .4774 | +.0677 [.0479, .0912] |

The comparison used radial coordinates and fixed schedules. Every interval uses 12,000 paired resamples of streams with tails .025/6 for six primary comparisons. Fisher needed a lower limit above .001 nats saved against both Adam and whitening on all three panels. **Failed.** At 128 steps the Fisher disadvantage against whitening persisted on all three panels. On new radii it also lost its early mean advantage against Adam. The experiment does not establish a best optimizer across tuned schedules or compute budgets.

### What coordinates change

Write X for the training features, G = XᵀX/n and F = Xᵀ diag(p(1−p)) X/n, where p is the current forecast. Whitening uses the inverse of G. The Fisher update uses the inverse of F + 0.02 G. For invertible A, replacing X with XA changes both matrices by congruence, M ↦ AᵀMA. Since gradients change by Aᵀ, multiplying the new step back by A gives exactly the original step. The use of G in the damping term matters.

All mapped coefficient discrepancies stayed below 1.4 × 10⁻¹³ throughout training for whitening, Fisher and Adam with moments and steps computed in the original coordinates. Ordinary SGD matched its orthogonal control. Standard Adam’s mean reversal loss was .8780 in radial coordinates, 1.2685 in Cartesian, 1.5423 with the radius feature compressed, and .5632 in the rotated basis. These are different paths through the same set of functions.

## Separate speed, noise and angle

![Training loss and held cost of faster fitting](cost.png)

The following diagnostics were chosen after seeing the comparison. At step 32, Fisher reached training loss .3112 versus .3176 for whitening. For each stream we compared the earliest points reaching the worse of the two training losses, interpolating between updates. Fisher reached this level around update 23. Its mean reversal disadvantage shrank from .06769 to .02091 nats. The latter had an exploratory 95% paired interval [.01627, .02605]. Matching training loss changes the update budget and cannot prove that speed caused the entire difference.

We then replaced each sampled training label with its exact probability, preserving the inputs and starting weights. Fisher now led by .00347 nats on reversed angles at step 32. At matched training loss the gap was below .00001 nats. Exact probabilities are an oracle diagnostic unavailable in ordinary pretraining.

### When can we safely erase angle?

Take the mean of the scores at a point and its three quarter-turns. The linear and angular quadratic terms cancel, leaving just the intercept and radius term. Let c be this mean score, z the score at one angle, and σ the sigmoid. When the true probability is constant on the orbit, the exact expected reduction in log loss under uniform averaging is

    mean KL(Bernoulli(σ(c)) || Bernoulli(σ(z))).

This is a mean of scores before sigmoid. At step 32 on uniform angles this removed .01850 nats for whitening and .03018 for Fisher. It explains .01168 of the .03147 gap. The remaining .01978 persisted with radius alone.

If the target probability p changes around the orbit, subtract the covariance of p and z from the expression above. Useful directional information can make averaging harmful. If the evaluation distribution gives angles different weights, the four-turn mean need not be its mean score. The sign guarantee then also needs rechecking. The [13 Lean statements](RingLoss.lean) cover finite weighted losses, the KL identity, the covariance correction and the polynomial cancellation. They do not prove the observed training behavior.

### Information bound

For a separate affine score with temperature in [½, 3/2], antipodal balance gives zero mean signed affine margin and the [entropy lower bound](../ranking-loss/ENTROPY.md) is .56234 nats. Our fitted affine reference scored .72945, .74591 and .82315 on the three panels. The tilted fourth panel changes the mean margin. Its mean reference bound was .56214 and the mean observed loss .72926. This bound does not constrain quadratic heads.

## Reproduce

Use Python 3.11 with NumPy, SciPy, Matplotlib and PyTorch. Run the following in this directory. The first three scripts produce the fit, evaluation and diagnostic arrays locally. The audit independently replays three streams with PyTorch and checks the primary losses and KL calculations. Doubling the reversal quadrature resolution changed the primary mean contrasts by less than .0001 nats.

```sh
python rings.py
python evaluate.py
python mechanism.py
python audit.py
python visual.py
python export.py
python assemble.py
node test.cjs
```

The [design](PLAN.md) and [reference](REFERENCE.md) describe data and criteria. [Diagnostics](MECHANISM.md) were subsequent. [Primary output](eval.log), [matched-loss output](mechanism.log), [numerical audit](audit.log) and [checkpoint metrics](summary.json) include the other panels and budgets. Calibration uses 10 equal-width bins and the true probabilities. The interactive display uses the first stream specified before scoring.
