# How much is another memory read worth?

Attention entropy describes how spread out attention is. The value
of reading memory is the change in predictive loss caused by making
that memory available. In an eight-window development probe, the
model's predictions sometimes moved away from the observed token
when it could read older keys. The largest learned signed gain
also stayed well inside a regime where the gate can bend retrieval
boundaries while preserving the topology of each fixed-key region.

## From attention mass to predictive value

Let p be the attention distribution before pruning, and let S be
the retained keys with total probability m. The conditioned
distribution gives each retained key probability q(i) = p(i) / m.
The log ratio log(q(i) / p(i)) is therefore −log m on every retained
key. Averaging that constant under q gives the exact local identity

$$D_{\mathrm{KL}}(q\|p)=-\log m.$$

This measures how much the attention distribution has changed at
the same score row. If the value vectors have norm at most R,
the difference between the two attention reads has norm at most
2R(1 − m). This follows by writing the dense read as the mixture
of the retained and omitted reads. Neither quantity contains the
realized next token.

For next-token prediction, let C denote recent context, O denote
older context, and Y denote the next token. Under the true
conditional distributions, the expected log-score advantage of
reading O given C is conditional mutual information I(Y; O | C).
For two actual model forecasts on a fixed context pair, expected
log-score gain is the reduction in their respective KL distances
from the same outcome law. A finite model can move its forecast in
the wrong direction. The observed log-score change estimates
prediction utility directly. Output KL measures how much the
forecast moves under the model's own probabilities. [Proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

At a fixed read budget, sorting by expected predictive gain
maximizes additive expected utility if the interventions compose
independently across the allocated positions. The finite Lean proof
also bounds regret by 2kε when all predicted gains have absolute
error at most ε and k decisions may be selected. The result explains
why an attractive uncertainty signal needs out-of-sample gain
calibration. [Budget proofs](ReadBudget.lean) · [Information identities](RetrievalInformation.lean)

## Some curved regions are still topologically simple

For fixed keys, a strict top-k decision region is where each selected
key beats each excluded key. With a linear score, these inequalities
are open halfspaces. The signed head applies the coordinate map
Tᵢ(x) = x(1 + gᵢ tanh x) to the query before the linear score,
so the same region is pulled back through T.

The derivative is 1 + gᵢ(tanh x + x sech² x). From
cosh² x ≥ 1 + x² and 2|x| ≤ 1 + x², the absolute value of the
parenthesized term is at most 3/2. If |gᵢ| < 2/3, every coordinate
derivative is positive and every coordinate map tends to both
unbounded ends. This makes T a smooth invertible change of
coordinates. A nonempty strict decision region in this regime is
homeomorphic to its linear counterpart. The argument fixes the
keys and acts on the head's query coordinates. A point cloud from
many contexts can have other geometry and requires its own controls.

![Top-one regions for three fixed keys with the linear and signed query maps](../demo/signed-rank-cells.png)

The illustration uses gains of ±0.60 so the bending is visible.
The actual signed checkpoints have much smaller gains. Nonlinear
expressivity can still differ on fixed inputs. With queries
±(1, 1), weighted key difference (1, −1), and gains (1/2, −1/2),
the signed rule gives the same key a positive gap on both queries.
Any fixed multiplicative linear rescaling gives opposite gaps.
[Mirrored-query witness](OlderReadMirrorWitness.lean) · [Derivative-bound lemmas](RankChartBound.lean)

Within a fixed support, the Hessian of logsumexp is the categorical
Fisher matrix. Its quadratic form is the weighted variance of a
logit perturbation. Pulling it back through the head's score Jacobian
measures which query directions affect attention to second order.
A second pullback through the decoder can measure terminal
prediction sensitivity. At a hard top-k boundary, the smooth
calculation applies on each side and the selected support must be
tracked explicitly. [Information geometry](https://link.springer.com/book/10.1007/978-4-431-55978-8)

## Observed on the development probe

![Learned gains remain below the fixed-key topology bound. Some older reads hurt observed token prediction despite nonzero output KL.](../demo/retrieval-information-development.png)

CPU job 55189374 evaluated six matched fits at four checkpoints
on the same eight development windows, with 925 scored positions
per fit. The numerical conditional-KL identity held on every
audited old-score row. The largest signed gain was **0.04386**
compared with the sufficient bound of **2/3**. Final mean normalized
old-key entropy across fits ranged from **0.805 to 0.829**.
Each fit had at least one window where older reads hurt actual
predictions. For one signed fit and window, the model's forecast
moved by **0.02142 nats per token** in output KL while observed
loss increased by **0.02433 nats per token**. At the final
checkpoint, the mean gain from retaining older reads ranged
from **0.02297 to 0.03784 nats per token** across the six fits.

These values describe a repeated development probe. The six fits
share the same eight windows. The probe establishes concrete
counterexamples to using forecast movement as utility. It does
not establish calibration or an advantage on independent text.

[Development aggregate](retrieval-information-development.json) ·
[Lean information audit](RetrievalInformation.audit) ·
[Lean mirror audit](OlderReadMirrorWitness.audit) ·
[Lean chart audit](RankChartBound.audit)
