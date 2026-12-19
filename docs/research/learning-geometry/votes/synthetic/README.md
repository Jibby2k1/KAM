# What if the right interaction starts with the wrong sign?

[Training curves](signed.svg) · [Measurements](summary.csv) · [Decisions](decisions.csv) · [Loss guarantee for a fixed edit](../moments/)

![How signed, flipped and random initializations change through training on the mixed rule](signed.svg)

A quadratic statistic can say that two groups of clues interact. To use them, the reader also needs to know which answer the combination favors. We fit the same 27-parameter dot reader from several starting directions on fresh generated data. A signed start sped up early learning in optimizer steps. Ordinary training reached essentially the same final loss. Estimating the starting direction itself took extra work.

## Generating the task

Each of 32 independent blocks has two hidden six-dimensional unit vectors, each with three random nonzero entries equal in magnitude. On each request x and z are independent vectors of fair signs. The hidden product U is the product of their projections on these two hidden directions. A shortcut sign C agrees with the sign of U on 87.5% of training and calibration cases in expectation. The primary test reverses that rate to 12.5%. One in eight sources also has a genuine direct clue D taking values ±1. It is zero elsewhere.

The true logits in the pair, mixed, direct and null worlds are 1.65U, 1.65U+2D, 2D and zero. The reader sees x, z, C and D. It has a 15-term additive score including a constant plus a product of two learned projections, with six parameters each. All arms see 48 fit, 32 calibration and 128 test sources per block, 16 requests each. Outcomes share draws across worlds and shifts. Test loss integrates the exact target probabilities on the newly drawn inputs. Every model was calibrated independently by a nonnegative scale and intercept on the calibration split alone.

## How the signed start works

First estimate what a simple additive fit misses. On each of three folds, predict using only the other folds. Also remove what their additive predictors explain about each of the 36 cross products. Take the average matrix of the remaining products times prediction errors. Use its leading left and right singular vectors, each multiplied by one half, to initialize the product. All initializations use the same fitted additive weights.

Reversing one vector keeps the same initial squared alignment with the true product, 86.3% on the mixed task. Its signed cosine goes from +.928 to −.928. A random start averages 4.0% squared alignment. At step 8, a signed start saves .18780 [.17039, .20489] nats over random on the reversed mixed task. At step 96 the corresponding gain is .000014 [−.000256, .000363]. At that point removing the signed reader's learned product raises loss from .5421 to .6941. Removing the direct clue on the rare mixed rows raises .4135 to .655. Both paths influence predictions.

## Controls and stop rule

S is signed, U takes entrywise absolute values before the decomposition, F reverses the starting sign, J permutes whole sources within folds, N uses the smallest singular direction, R uses a random unit pair and P0 uses the first coordinate. Random and permuted arms each average three starts. L is additive only, ALL fits all cross products, LOCK fixes the signed direction and fits a multiplier, ONE uses the first pair, ORACLE knows the true product. References use .01 quadratic regularization on the mean negative log likelihood, with a factor of one half. The matched arms use the same penalty with full-batch Adam at .03 for 96 steps.

Thresholds were fixed before the new fits. Require .005 nats of savings, with an adjusted positive lower bound, against each of R, U, J, N, F and ALL at the endpoint on both interaction tasks under reversal. Only the two contrasts against ALL passed. Require the same threshold over R and U at step 8 on both tasks. All four passed. Eight noninferiority tests required an adjusted upper bound on harm below .005 against R. Six passed. Rare direct-only cases missed on both shifts, with upper bounds .00738 and .00713. The full rule failed. All intervals use 80,000 paired bootstrap samples of 32 blocks and a two-sided Bonferroni correction over 24 tests. The artificial rule has rank one. The result has no direct language-model implication.

Run `bash reproduce.sh` with NumPy 2.3.5 and Python 3.12 in this directory to regenerate the tables from scratch. Run `python3 signed.py` to draw the chart.
