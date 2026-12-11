# Should the optimizer learn from actual memory hits?

An update can improve a token’s score and still spend much of that advantage redistributing probability among competing words. In the [first six-weight comparison](ONLINE_FISHER.md#why-did-the-early-lead-shrink), the difference between expected and actual memory use cost 3.746 millinats per target when comparing full Fisher with Adam 0.03. We tested whether giving the optimizer the correct hit pattern during training changes that outcome.

## Two local geometries for the same forecast

Let $m$ be the current decoder’s probability that the next token is in the set of remembered candidates. Hold the decoder, support and features fixed for one receiver step. The reader reallocates only this mass. For candidate features $x_i$ and positive base weights $q_i^0$ inside that set,

$$
A(\theta)=\log \sum_i q_i^0 e^{x_i^\top \theta}, \qquad
q_i(\theta)=q_i^0 e^{x_i^\top\theta-A(\theta)}.
$$

Write $H$ for the observed hit indicator. The part of the loss that depends on the receiver is $H(A(\theta)-x_y^\top\theta)$. On a miss we omit the entire term. Differentiating the log normalizer gives the feature mean $\mu$, and differentiating again gives $C=\sum_i q_i(x_i-\mu)(x_i-\mu)^\top$. Therefore

$$
g=H(\mu-x_y), \qquad \nabla^2\ell=HC, \qquad F=\mathbb E_{y\sim P_\theta}[\nabla^2\ell]=mC .
$$

For the last equality the expectation uses the model’s own predictions. On a training batch the difference is the average of $(H-m)C$. This can be nonzero even when the average hit rate is perfectly calibrated. For two equally frequent contexts with $m=1/2$, let scalar feature variances be 4 and 1. If only the first context hits, the observed curvature is 2 and the predictive curvature is 1.25. Swap the two hit indicators and observed curvature falls to 0.5. The average hit rate stays at one half. In one dimension matching the exact step cost can cancel a change in magnitude. With multiple features, the update can also change direction.

## How to isolate the signal

Every arm receives the same labels and applies the same gradient formula at its own parameters. Only the matrix used to scale the running first moment changes. The predictive arm uses $mC$, and the observed arm uses $HC$. Both have a diagonal control. The other eight full-matrix controls shuffle hit indicators within the same update batch, predicted-mass decile and logarithmic support-size bin. The actual training gradient always uses the correct label. This compares the true location of hits with random assignments preserving those coarse totals. No evaluation label participates in an update.

Each of three seeds shares one native decoder training path across twelve heads, starting at decoder step 8,704. The 128 updates per head cover 124,154 fitting targets per seed. Damping uses one percent of that arm's mean predictive Fisher diagonal plus $10^{-8}$. Each resulting direction is scaled to match the original Adam 0.03 head's exact predictive KL on that batch. We check native decoder and Adam state hashes at updates 0, 8, 32 and 128. The endpoint model, evaluation losses and final distance from initialization remain free to differ.

At age 128, the observed full Hessian must beat both predictive Fisher and the average of eight shuffled losses on FineWeb-Edu by at least 0.5 millinats per token in each seed with both paired 95% lower bounds above zero. The 4,000 draws resample whole hosts, retain all seeds and weight by target count. Publisher panels use the same method by date and are descriptive. The intervals condition on the observed seeds and eight fixed shuffles. This is a comparison on opened panels disjoint from training.

## What the learning curves show

![Full observed curvature briefly improves over the model Fisher. The shuffled comparison stays near zero on web text.](../demo/hit-curvature.png)

| Gain of observed curvature, millinats per target | Over predictive Fisher | Over mean shuffled loss |
| --- | ---: | ---: |
| FineWeb-Edu, step 8 | +0.218 [0.140, 0.302] | −0.007 [−0.042, 0.029] |
| FineWeb-Edu, step 32 | +0.067 [−0.044, 0.180] | −0.019 [−0.085, 0.050] |
| FineWeb-Edu, step 128 | +0.002 [−0.018, 0.021] | +0.005 [−0.004, 0.013] |
| APNIC, step 128 | +0.009 [−0.007, 0.025] | +0.004 [−0.004, 0.013] |
| DataCite, step 128 | −0.007 [−0.044, 0.026] | −0.042 [−0.067, −0.022] |

**Both primary comparisons failed.** At step 8 the shuffled conditions already matched the apparent lead over predictive Fisher. At step 128 on 53,999 web targets across 64 hosts, predictive Fisher and the observed Hessian gave perplexities of 26.96595 and 26.96589. The actual placement of hits has no demonstrated benefit here. On the descriptive DataCite panel the shuffled average even scored better than the observed update.

Where did the difference go? At step 128 the observed arm gave up 0.1956 millinats in alignment and saved 0.1383 in predictive KL plus 0.0595 in the support correction. The three contributions nearly cancel. Even an update based on the exact training-loss Hessian need not improve predictions at a matched budget. The [forecast decomposition](SUPPORT_SPLIT.md) shows a much larger effect from the choice of which part of the prediction to replace.

All 4,608 matched steps were within $1.20\times10^{-7}$ relative KL error. The shuffles changed 31.89–32.34% of fitting indicators. Reconstructed reference coefficients and grouped losses matched exactly. The pointwise accounting residual was below $2.5\times10^{-15}$ nats. The [CPU derivative fixture](receiver_checks/test_hit_geometry.py) separately differentiates the observed loss and predictive divergence. [Full results](HIT_CURVATURE_RESULTS.json) · [Training rule](receiver_checks/hit_geometry.py) · [Numerical checks](receiver_checks/README.md)
