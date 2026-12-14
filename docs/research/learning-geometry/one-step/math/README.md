# Why perfect gradient alignment can still hurt prediction

Take a one-parameter model. An extra training signal points exactly along the gradient of a held-out conditional loss. A larger gradient sounds helpful. Yet the adaptive optimizer can take a **smaller** step than it would have taken without the signal, leaving the held-out prediction worse than the control. This can happen with the two Adam decay rates used in the decoder experiments.

![Two exact examples. An aligned correction helps SGD but hurts AdamW relative to their respective baselines. A block update improves a convex loss alone and hurts alongside its complement.](steps.png)

These are analytic examples. Neither panel contains trained-model measurements.

## A one-coordinate reversal

Use the wrong token’s logit relative to the correct token in a two-token group. Its conditional negative log likelihood is

$$L(z)=\log(1+\exp z).$$

This function is strictly increasing. Its derivative is positive, so **any** positive change in a scalar training gradient has cosine alignment +1 with the diagnostic gradient. A training row can realize a change from 1/4 to 1/2 by starting the wrong class at odds 1 to 3 and tripling those odds. That row can be a different context from the held example. The only shared quantity needed is a scalar parameter entering each wrong logit with coefficient one.

Let the first gradient be $h=1/4$. At the second update, compare $g=1/4$ to $g'=1/2$. Both are below the unit clipping threshold. Start moments at zero. Bias correction with $\beta_1=0.9$ and $\beta_2=0.95$ gives the direction

$$U(g)=\frac{(0.9h+g)/1.9}{\sqrt{(0.95h^2+g^2)/1.95}+\epsilon}.$$

At the two gradients this yields

$$U(1/4)=\frac{1/4}{1/4+\epsilon},\qquad U(1/2)=\frac{29/76}{\sqrt{33/208}+\epsilon}.$$

For every $0\leq\epsilon\leq 1/40$, the second direction is strictly smaller. The denominator grows faster than the numerator. With any common post-decay logit $z$ and any positive learning rate $\eta$,

$$L(z-\eta U(1/2)) > L(z-\eta U(1/4)).$$

Both updates reduce the loss from the post-decay reference. The **additional signal** hurts relative to the uncorrected update. SGD reverses this ordering. In panel A each optimizer is compared to its own uncorrected step at $z=0$, $\eta=0.002$ and $\epsilon=10^{-8}$ for AdamW. These are illustrative constants. A first gradient of 1/4 can come from a different preceding row.

The general accounting identity uses bias-corrected first moments $m,m'$ and **square roots** of bias-corrected second moments $v,v'$.

$$U'-U=\frac{m'-m}{v'+\epsilon}-\frac{m(v'-v)}{(v+\epsilon)(v'+\epsilon)}.$$

The first term changes the numerator at the corrected denominator. The second changes the denominator at the original numerator. This ordering is one exact decomposition. Clipping can also change gradients in nominally untouched coordinates. Record both clip factors and the actual parameter displacement.

## A block can rescue a baseline and impede a joint update

Use four losses at one fixed optimizer state. Let $a$ be the uncorrected step, $b$ the step with only the second feed-forward block’s update replaced, $c$ the step with only its complement replaced and $d$ the full corrected step. Here “replaced” means taking the corresponding parameters from the corrected step after optimization.

| Comparison | Loss saving |
|---|---|
| Restore the block to the baseline | $a-b$ |
| Keep the block in the full update versus removing it | $c-d$ |
| Apply both edits | $a-d$ |

Define the **loss interaction** $I=d-b-c+a$. Then

$$I=(a-b)-(c-d),\qquad a-d=(a-b)+(a-c)-I.$$

A positive interaction reduces the combined saving relative to the sum of individual savings. An interaction defined on savings has the opposite sign. Averaging over the two possible orders allocates $(a-b)-I/2$ to the block and $(a-c)-I/2$ to the complement. This is bookkeeping. Neither allocation establishes necessity.

In panel B, $x$ controls the block edit and $y$ the complement. The convex loss $(1-x-y)^2$ takes values $1,0,0,1$ at the four corners. Each edit helps alone. Applying both erases the gain. For a general quadratic, the mixed term $txy$ is exactly the loss interaction at doses $x,y$. The four-loss identity holds for arbitrary nonlinear losses too.

## What to test on the decoder

1. From the same pre-step state, preserve minibatch, teacher, clipping procedure, auxiliary paths, optimizer moments and learning rate. Measure the gradient difference and the realized parameter displacement separately.
2. For a linearized saving $p=-\nabla L\cdot\Delta\theta$, compare to the exact saving $s$ on a disjoint batch. If $|s-p|\leq b<p$ then $s>0$. An empirical residual is an after-the-fact check. An advance guarantee requires its own justified bound.
3. Report both block contrasts and the interaction on the same examples. Compare to other blocks and norm-matched shams. Only a matched local conclusion follows from one update.

## Verification

[Step.lean](Step.lean) checks the bias-corrected moments, reversal, strict ordering for the log loss, optimizer decomposition, margin criterion and four-loss formulas including the quadratic examples. The argument about how training logits realize the supplied gradients uses the elementary logistic derivative outside Lean. The proof concerns exact real arithmetic, supplied gradients and a single step. It makes no statement about floating-point trajectories, observed decoder effects or convergence.

Run `sh verify.sh` with Lean and Mathlib 4.23.0 available on the search path. [Step.log](Step.log) lists the standard axioms for all eleven checked theorems. [plot.py](plot.py) regenerates the illustration with Pillow and Arial or DejaVu Sans.
