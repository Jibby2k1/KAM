# Learning to read information that was already there

[Try the interactive lesson](https://www.raulv.dev/KAM/decoding.html) · [Earlier training experiment](../errors/) · [Scorecard](../../BENCHMARKS.md) · [Log-loss proof](projection/) · [Kernel proof](slope/)

**A reader can preserve every input and still struggle to use the right two clues together.** We stopped a small model at five stages, froze its features and asked what the best simple prediction layer could do. Training made a familiar rule much easier to express. Changing how we measured distances could also make the features look better or worse with identical predictions.

![The best logistic reader catches up with the information in the task while a kernel score changes under rescaling](geometry.svg)

## The model and the question

Draw eight signs. The first two, A and B, give a product U = AB. In the positive task the first slot is correct with probability .8 when they match and .2 when they differ. A third sign C usually agrees with U in training. On the reversed test it usually disagrees. The other five signs are independent noise. We use the slot label before randomly assigning slots to answers. All panels reuse the [bilinear training data](../errors/bilinear/) from 24 blocks and three starts per block. This is an exploratory analysis of an existing simulation.

Each of eight affine units produces a number z. The reader gets the eight numbers and eight products of adjacent numbers in a ring. Freeze those 16 features and allow an intercept and arbitrary coefficients in a logistic readout. The learned network with its calibration is a member of this family. We checked that the original eight numbers alone distinguished all 256 possible inputs at every checkpoint. This statement concerns exact discrete inputs. It says nothing about robustness to rounding or noise.

In the uniform positive case, the Shannon mutual information in nats is

$$I(Y;Z)=\log 2+.8\log(.8)+.2\log(.2)=.192745.$$

Knowing the features determines the input. The answer still has irreducible randomness. A reader restricted to a linear logit on the eight affine units alone can do no better than chance here. At a constant forecast of one half, every coordinate has zero correlation with the residual, so the convex log loss is stationary. Adding the eight product features permits a different result.

| Uniform positive case | Start | Update 16 | Update 32 | Update 96 |
|---|---:|---:|---:|---:|
| Fraction of squared rule in the span | 28.7% | 76.9% | 90.2% | 92.6% |
| Gain over chance with best logistic head | .05548 | .15180 | .17675 | .18080 |
| Gain over chance with trained head | −.00678 | .04756 | .14447 | .16040 |

The table uses the projected reader (BW). Gains are expected log-loss reductions in nats per answer after calibration for the trained head. The ideal head has access to the exact answer law. At initialization the gain for the trained head can be negative because calibration used the familiar distribution. The [full table](reader/means.csv) includes ordinary training (BO), the first update, both orientations, a null task and noisy supervision. The ordinary reader also learns the interaction. No lasting advantage of the projected training objective follows from these trajectories.

## How much could a better reader fix?

Let t be the true probability, q the best logistic fit to the frozen features under the chosen evaluation law, and p the calibrated prediction. Then

$$L(p)-H(Y|X) = \mathbb{E} D_{KL}(t\Vert q) + \mathbb{E}D_{KL}(q\Vert p).$$

All divergences are between Bernoulli distributions. To check this, expand the two log losses. The remaining cross term averages the residual q−t against the difference between two logits. This difference lies in the feature span, and the first-order conditions make the average zero. [Lean derivation](projection/) includes what changes with approximate fits, different weights and a wider feature set.

At update 96 on the reversed positive task, the trained reader lost .53821 nats, the best logistic head .51050 and the true law .50040. Thus .02770 of .03781 excess nats could in principle be recovered with the same features. Across the three non-null tasks and both training methods the share was 70–74%. This includes distribution shift, sampling and calibration. It cannot all be attributed to the optimizer.

## Try a reader that only sees interactions

How much of that headroom survives with actual training labels? Remove the constant and all eight single-sign directions from each product, using the uniform cube. Orthonormalize the eight remaining product directions. Fit a regularized logistic head with a fresh intercept. Compare with restoring all eight linear directions and with all 28 pair products of the original signs. Each fit uses the original 48 training sources and 32 calibration sources. Only the earlier ideal head uses evaluation probabilities for fitting.

| Reversed task, update 96 | Trained BW | Learned pairs only | Pairs and linear terms | All 28 pairs |
|---|---:|---:|---:|---:|
| Positive | .53821 | .51974 | .56980 | .51537 |
| Negative | .53184 | .51745 | .56465 | .51348 |
| Noisy training | .56308 | .53919 | .59386 | .53450 |

For the positive rule, the pair-only refit saved .01847 nats [.01478, .02237] relative to trained BW. With the shortcut still familiar it saved .00754 [.00581, .00933]. The complete pair basis saved a further .00436 [.00310, .00574] on reversal. [Intervals](reader/contrasts.csv) resample 24 independent blocks 40,000 times after averaging starts. These paired 95% intervals describe previously studied tasks and have no multiplicity adjustment.

There is a powerful built-in advantage to dropping single signs here. Flipping every input sign preserves each pair product and the true rule, but exchanges familiar and reversed probabilities. A pair-only function therefore has exactly the same expected loss at every shortcut prevalence under this generator. This restriction could destroy a genuine one-clue rule. The fits also differ in rank and use features learned on the same labels. Neither a general architecture advantage nor a natural-language gain has been established.

## A link to information theoretic learning

[Sánchez Giraldo and Príncipe](https://arxiv.org/abs/1301.3551) define a matrix analogue of conditional entropy using a joint kernel matrix. Use order two, natural logarithms and a Gaussian similarity K on features. The label kernel is one for matching answers and zero otherwise. We make the distribution exact by expanding each vertex into four copies with the likely answer and one with the other answer. Normalize each Gram matrix to trace one. For a matrix G, the entropy is minus the log of the trace of its square. Joint entropy uses the trace-normalized elementwise product.

For two independent draws, write m = E[2Y−1 | X] = .6U. Their conditional chance of label agreement is (1+mm′)/2. Taking label entropy minus conditional matrix entropy gives

$$J = \log\left(1+\frac{\mathbb E[mm' K^2]}{\mathbb E[K^2]}\right).$$

This answers a question about neighbors. Do nearby examples agree about the answer more than two independent draws would? Reversing the sign of the rule leaves this statistic unchanged. It cannot specify the direction in which a forecast should move. For very narrow Gaussian kernels on an injective finite representation, only identical inputs contribute in the limit. Here J tends to log(1.36), about .30748 nats, even at initialization. This exceeds Shannon mutual information on the same inputs. The quantities have different definitions.

**A check on the measuring instrument.** Multiply alternate affine units by 10 and .1. Divide the corresponding linear prediction coefficients by those same factors. Every adjacent product stays fixed, so every logit is preserved. At half the root mean square pair distance, the mean score moved from .20095 to .12641 after 96 updates. The difference disappears after centering and whitening all 16 features, giving .12977 both ways. [Four widths](kernel/summary.csv) · [Paired changes](kernel/controls.csv). Whitening uses the known uniform input law. It removes invertible linear changes of coordinates here. It offers no general immunity to nonlinear transformations.

**Why wide kernels track a projection.** Write squared distance as r and put $K^2=\exp(-sr)$, where $s=1/\sigma^2$. Assume a finite support and a centered signal m. At s = 0 the numerator vanishes. The derivative is

$$J'(0)=-\mathbb E[mm'\|f-f'\|^2]=2\|\mathbb E[mf]\|^2.$$

The two individual norm terms cancel because m has mean zero. Independence factors the cross term. For centered, whitened features the final squared norm equals the mean-square energy of the orthogonal projection of m onto their span. The [formal argument](slope/) verifies the finite weighted identity and derivative. The projection interpretation uses the additional whitening condition.

If the width equals c times the root mean square pair distance, the 16 whitened coordinates have mean squared separation 32. Hence the limit of $c^2J/.0225$ as c grows is exactly the fraction of the squared product rule in that span. At update 96, c = 128 gives .926074 versus .926065 by direct projection. At c = .5 the same substitution gives 1.442. The asymptotic normalization is inappropriate there. [All widths and errors](kernel/limit.csv).

**What if the slope is zero?** The next derivative can detect an interaction. When every first moment vanishes and m is centered, put $M_{ij}=\mathbb E[m f_i f_j]$. Expanding the square of the squared distance gives

$$J''(0)=2(\mathrm{tr}\,M)^2+4\sum_{i,j}M_{ij}^2.$$

Here the derivative is with respect to inverse squared width, at zero. For the eight raw independent signs in the positive task, only the two symmetric AB entries are nonzero. Both equal .6. The slope vanishes and curvature is 2.88. Supply AB as a ninth feature and the slope becomes .72. This gives a testable way of describing what the feature transformation accomplished. An interaction that required multiplying two features is now available as a single direction. Neither derivative tells us which sign of the rule is correct.

## Reproduction and scope

From this directory run `bash reproduce.sh` with Python 3.12, CPU PyTorch 2.7.1 and NumPy 2.3.5. Keep the adjacent errors/bilinear directory. It supplies the original training code. The script uses a temporary workspace and compares every aggregate against the saved tables. Use `python3 figure.py` to redraw the figure. Run `node test.cjs` for the interactive checks. The two proof folders include their own runners for Lean and Mathlib 4.23.0.

Each feature column has uniform second moment one before scaling by 1/√32. The intercept is 2/√32. The squared-loss ridge fit uses .01 times the squared coefficient norm and the logistic fit uses .0025 times half that norm. Both include the intercept. Calibration follows the original scale grid and intercept search. In the tables, sq means squared loss, ce means logistic loss and suffix 1 restores the linear terms. The initial features provide an untrained control. The optimum uses no regularization and is recomputed separately for each law.

Independent implementations reproduced 1,296 optimal-readout comparisons to within 5.0 × 10⁻¹⁶ nats and 1,296 refit scores to within 5.0 × 10⁻¹⁴. The explicit 1,280-row kernel calculation and pair formula agreed to within 9 × 10⁻¹⁶ on the checked examples. Results are descriptive. The study never fitted a model using the matrix score and never used new text.
