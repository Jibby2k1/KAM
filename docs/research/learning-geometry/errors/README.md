# What can a prediction error tell us?

[Interactive lesson](https://www.raulv.dev/KAM/errors.html) · [Scorecard](../../BENCHMARKS.md) · [Shortcut theorem](shortcut/) · [Changing the first update](steps/)

**An error signal can disappear while the real problem gets worse.** We found an exact example, then tested a correction in a small memory task. It helped a spline learn the rule earlier when a shortcut became misleading. The gain largely disappeared with more training. A bilinear reader finished with lower mean loss, and a simple regression on clue pairs did even better.

![Accuracy by update for the positive rule and paired changes in loss on three simulated conditions](projection.svg)

The first three rows use the same spline. The original penalty asks which pairs of clues predict the errors. The projected penalty first removes what the individual clues can predict about those pairs. The lower panel compares projection with ordinary training. In the familiar condition the shortcut remains reliable. In the reversal condition it often points to the wrong address. The two panels reuse the same draws.

## What the errors leave out

![Identical marginal error laws hide a null rule and two opposite interactions](example/rules.svg)

Take two independent fair signs $A,B$. The chance of yes is $1/2+\delta AB$. A reader always predicts $1/2$. Its error $r=Y-1/2$ takes the values $\pm1/2$ equally often at every signal strength. Changing the sign of $\delta$ reverses the correct rule. Every statistic of that marginal error law stays exactly the same.

[Príncipe’s information-theoretic learning](https://link.springer.com/book/10.1007/978-1-4419-1570-2) motivates looking at entire distributions using kernels. Here the choice of variables is decisive. Two independent draws match on all three bits with probability $1/8+\delta^2/2$, compared with $1/8$ under independence. That difference measures dependence, but squaring loses the sign. The signed moment $E[rAB]=\delta$ tells us which way to move. For $\delta=0.3$, using the correct rule saves 0.192745 nats over the constant forecast. Applying the opposite correction costs 0.639032 nats.

[Finite proof](collision/) · [Five exact laws](example/exact.csv) · [Gaussian similarities](example/kernels.csv)

## How a shortcut fools the measurement

Write $U=AB$. Let a third sign $C$ have correlation $\rho$ with $U$. The reader predicts $p=1/2+uU+cC$ with $|u|+|c|\leq1/2$. Only $U$ determines the true probability. The direct residual moment is

$$D_\rho=E[(Y-p)U]=\delta-u-\rho c.$$

Suppose $\delta=.2$ and $\rho=.8$. The reader can set $u=0$ and $c=.25$ and make the moment **exactly zero**. It has ignored the correct rule. Its mean squared probability error against observed labels, the binary Brier score, improves from .2500 to .2325 on the training law. Reverse the correlation and the score rises to .3925.

The [population proof](shortcut/) gives a general statement. Keep $u$ fixed, start from $c=0$ and write $G=D_\rho(0)^2-D_\rho(c)^2$. On reversal the extra Brier cost equals

$$G+(1+\rho^2)c^2.$$

Any improvement in this moment achieved by adding only the shortcut necessarily worsens Brier loss on reversal. A different measurement separates the two contributions. Remove the projection of the true feature onto the shortcut.

$$E[(Y-p)(U-\rho C)]=(\delta-u)(1-\rho^2).$$

Now the shortcut coefficient drops out. This measurement can also miss harmful shortcut use. It vanishes when the true coefficient is correct regardless of how large the shortcut coefficient is. Perfect correlation destroys identification, and reusing a training projection after a distribution shift can bring the shortcut back. The exact result concerns probabilities affine in the two signs. The experiments use neural logits and estimate projections on finite data.

## From a measurement to a training rule

We gave each simulated source two memory slots holding opposite answers in random order. Eight signs describe the request. A product of two signs determines which slot is right 80% of the time. A shortcut mirrors the product in 87.5% of training and calibration examples in expectation. At evaluation it does so in 12.5% or 87.5%. In separate conditions the product predicts the opposite slot, training labels are asymmetrically corrupted, or slot choice carries no information.

Each model predicts a slot probability. For a feature map $F$ of the clues, each source contributes a vector $m_h$, the mean of $(y-p)F$ across its 16 requests. We add the following term to ordinary cross-entropy.

$$M=\frac{\|\sum_h m_h\|^2-\sum_h\|m_h\|^2}{H(H-1)}.$$

Expanding the square leaves exactly the dot products between distinct sources. This is related to [kernel conditional moment tests](https://arxiv.org/abs/2002.09225). With a fixed reader and independent sources sharing the same mean, the expectation is a squared population moment. A sample value can be negative. Distinct source laws can also produce genuinely negative alignment. The [proof and counterexamples](moments/) explain why the expectation argument cannot simply be applied to a model trained on those samples.

The [first experiment](direct/PLAN.md) used all pair products, a constant and a fixed scaling. It passed 6 of 25 checks. **None of 15 required predictive gains passed.** Reversing a useful cue hurt more than flipping a noise sign, but the ordinary reader had learned to use the cue too. [Scores](direct/summary.csv) · [All decisions](direct/decisions.csv)

The [follow-up](projected/PLAN.md) used 24 new blocks. We regressed all 28 pairwise products on the individual signs and a constant using training inputs only, then rescaled the residual features to identity covariance. No product was singled out. The slope along the shortcut at a fair forecast averaged −.112949 for the original cross-source objective. After projection it was +.002382. The full squared moment including same-source pairs had zero linear slope to numerical precision. Excluding those pairs left a small push against the shortcut. These [derivatives](projected/tangent.csv) describe a specific reference forecast. The learned models start at slightly different probabilities from one half.

| Savings over ordinary spline, nats per answer | Reversal at 32 | Familiar at 32 | Reversal at 96 |
|---|---:|---:|---:|
| Agreement | .03560 | .00540 | .00168 |
| Disagreement | .03126 | .00542 | .00272 |
| Corrupted training labels | .04663 | .00764 | .00094 |

Every early difference in this table was positive in all 24 blocks. The gains on familiar data missed the .01 threshold. At update 96 every adjusted interval for the reversal gains shown includes zero. The stronger bilinear reader had lower mean terminal loss in all six signal and shift combinations. The pairwise ridge control uses a different parameterization and no iterative training. It directly fits probability residuals on the same interaction basis. The privileged count reference alone receives the true pair.

### Reading the decision tables

The first experiment used 16 blocks. The follow-up used 24. Each independent block contained 48 training, 32 calibration and 128 evaluation sources. Three starts shared the same data. We calibrated scale and intercept separately for each reader and checkpoint before generating held data. We averaged starts within block and used 60,000 paired whole-block draws for 95% intervals with Bonferroni tails. The follow-up measured six early gains per signal, two final gains per signal and four safety checks. A gain needed a positive lower bound, 18 positive blocks and a mean of at least .01 nats at 32 or .005 at 96.

The original wording about the familiar shortcut allowed two readings. The code sealed before evaluation calibrated on familiar and tested on reversed. We preserved that result and also checked familiar evaluation. Each reading has its own 28-test adjustment. The same four safety checks passed under both. Neither reading supported the full claim. These are synthetic results only.

| Evaluation | Early gains | Final gains | Total |
|---|---:|---:|---:|
| [Reversed](projected/decisions.csv) | 18/18 | 0/6 | 22/28 |
| [Familiar](projected/familiar.csv) | 10/18 | 0/6 | 14/28 |

[Interpretation note](projected/INTERPRETATION.md) · [Scores and edits](projected/summary.csv) · [Block effects](projected/paired.csv)

## Does the correction help the stronger reader too?

We repeated the comparison in the **bilinear reader** on 24 further independent simulated panels. This time the primary evaluation was explicitly the reversed shortcut after familiar calibration. The five learned variants had the same 88 slots and took 96 updates. BO is ordinary training, BM the original penalty, BW the projected and whitened penalty across distinct sources, BJ a pair-shuffled control and BF the same projection including within-source pairs. The [table of means](bilinear/summary.csv) also includes ridge regression.

| BW saving over ordinary bilinear, nats | Reversal at update 32 [adjusted interval] | Reversal at update 96 |
|---|---:|---:|
| Agreement | .00904 [.00480, .01389] | +.000007 |
| Disagreement | .01019 [.00463, .01508] | −.000048 |
| Corrupted training labels | .02045 [.01206, .02977] | −.000040 |

The early advantage was smaller than in the separate spline experiment. In the agreement condition it missed the .01 minimum despite a positive adjusted interval. **Eight of nine early comparisons and zero of three persistence comparisons passed.** All eleven safety checks passed. The three separate intervals for including versus excluding same-source pairs were inside ±.005 nats at update 32. This limits how much that choice matters here. It does not isolate the causal contribution of each gradient term.

The [26 decisions](bilinear/decisions.csv) use paired starts, 60,000 paired resamples of 24 independent blocks, and Bonferroni-adjusted 95% intervals. Early success required all three comparisons against ordinary, original and shuffled training in each world. Persistence required .005 nats over ordinary in each world at 96. Both required a positive lower limit and at least 18 positive blocks. Safety required an upper loss penalty below .005 on familiar data at both checkpoints, rare familiar cases at 96, and both null conditions at 96. The two shifts share test draws. A [shape check](bilinear/FIX.md) caught duplicate ridge columns before calibration. The reproduction script runs that check before fitting any scale.

## Is the first optimizer step responsible?

In a [separate test](steps/) of the [earlier paired assignment task](../levels/dynamics/), a spline and a ReLU with a free linear term can express exactly the same functions. Even after matching all their predictions after one update, 97% of the original step-32 address gap remained. Repeatedly adjusting a branch learning rate helped more. The two methods approached the same final accuracy. This test uses two simultaneous requests and different training panels. Its scores should be compared within that experiment.

## Reproduction

Run `python3 verify.py` for the aggregate checks and `node test.cjs` for the interactive lesson. The three proof folders contain 81 Lean results with axiom logs. To retrain [direct](direct/), [projected](projected/) or [bilinear](bilinear/), copy its Python files, Markdown files and reproduce.sh into a separate clean directory. Run `bash reproduce.sh` there with Python 3.12, NumPy 2.3.5 and CPU PyTorch 2.7.1. This creates local model states and fresh checksums. All three clean reruns reproduced every published CSV byte in those folders in the original environment. For the exact example, run moments.py in an empty directory and then figure.py. Use plot.py beside the projected tables to redraw the main chart.
