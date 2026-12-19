# When does a residual moment buy better predictions?

Freeze a binary reader and choose a direction in which to change its logits. **Some step along that direction improves log loss exactly when the signed residual moment is nonzero.** The sign gives the local direction. The second moment of the edit controls how far to move safely. An estimate must survive both sampling error and distribution shift.

## Four corners as a check

Two independent fair signs $A,B$ give four equally weighted rows. Predict ½ everywhere. The true event probability is $1/2+\delta AB$. Changing logits along $A$ alone or $B$ alone can never help. The product $h=AB$ has moment $\delta$ and second moment 1.

| Knowledge about the target | Logit edit | Proven change in mean log loss |
|---|---|---|
| $\delta=1/4$ | $+AB$ | saves at least ⅛ nat |
| $\delta=-1/4$ | same $+AB$ | costs strictly more than ¼ nat |
| $\lvert\delta-1/4\rvert\le1/8$ | $+AB/2$ | saves at least 1/32 nat |
| $\lvert\delta-1/4\rvert\le1/4$ | no edit | zero |

The last two rows use the uncertainty rule below. These are bounds on a specified law. The [example](Parity.lean) proves them without fitting a model.

## Exact identity and a global bound

For a finite table use nonnegative weights, summing to one for expectations. Let $z$ denote fixed logits, $p=\sigma(z)$, $q\in[0,1]$ the target probability or binary label, and $h$ a fixed real direction. Write $\mathbb E$ for the weighted sum and define

$$M=\mathbb E[(q-p)h],\qquad B=\mathbb E[h^2],\qquad p_t=\sigma(z+th).$$

Let $S(t)$ denote baseline cross-entropy minus edited cross-entropy, using natural logs. Adding and subtracting the loss difference with targets replaced by $p$ gives

$$S(t)=tM-\mathbb E[D_{\rm KL}(\mathrm{Bern}(p)\Vert\mathrm{Bern}(p_t))].$$

Softplus has second derivative $p(1-p)\le1/4$. Along a displacement $d$ the second derivative with respect to path position is at most $d^2/4$. Comparing derivatives on $[0,1]$ twice bounds the KL remainder by $d^2/8$. Hence for every real step

$$Q(t)=tM-\tfrac18t^2B\le S(t)\le tM.$$

For $B>0$ the upper inequality is strict at every nonzero step. A wrong-sign or zero-moment edit increases loss. If $B=0$, all positive-weight rows stay unchanged.

## Choosing the step

Assume $B>0$. The quadratic lower bound peaks at $4M/B$ with value $2M^2/B$. This particular step guarantees improvement for nonzero $M$. A different step can maximize the actual saving. With a moment estimate $m$,

$$S(4m/B)\ge\frac{2}{B}\left(M^2-(m-M)^2\right).$$

This lower bound is positive exactly when $|m-M|<|M|$. A sufficient observable margin is $|m|>2\varepsilon$ if $|m-M|\le\varepsilon$ is justified.

**Allow uncertainty in both quantities.** Assume $|m-M|\le\varepsilon$, $0<B\le U$. Let $a$ be the point closest to zero in $[m-\varepsilon,m+\varepsilon]$. Choose

$$t_{\rm safe}=4a/U,\qquad S(t_{\rm safe})\ge 2a^2/U.$$

Indeed $aM\ge a^2$ and $B\le U$. At the admissible pair $(a,U)$ no other step attains this quadratic certificate. Thus this step uniquely maximizes the worst-case lower bound for the specified rectangle. It skips the edit when the interval includes zero. No claim of exact minimax log loss follows.

## Comparing interactions

Among a finite set choose the largest $2(|m_j|-\varepsilon_j)_+^2/U_j$. With simultaneous bounds, the selected saving is at least

$$\frac{2}{U_k}\left(|M_k|-2\varepsilon_k\right)_+^2$$

for every candidate $k$. This compares guaranteed gains. Scaling a direction also scales its moment and second moment, so raw moment magnitude alone is inadequate.

Sampling and transfer require separate checks. If estimates have finite-sample errors about fixed source moments, one conservative failure-probability bound for simultaneous coverage is $\sum_j\mathrm{MSE}_j/\varepsilon_j^2$ at positive sampling radii. It permits dependence across candidates and may exceed one. Add a valid source-to-target drift radius for each candidate before selection. The proof also covers weighted errors with zero cross moments, and bounds drift on common finite support through changes in both row weights and conditional probabilities. None of these supplies a numerical radius without evidence. Arbitrary source shift can reverse the sign.

## What a richer direction can recover

Let $r=q-p$. For a proposed residual predictor $h$, the fixed edit $4h$ saves at least $2(\mathbb E[r^2]-\mathbb E[(r-h)^2])$. If $a$ is the weighted least-squares projection of $r$ onto a direction space, residual orthogonality gives

$$2\mathbb E[a^2]-Q_h(t)=2\mathbb E[(a-th/4)^2].$$

Thus $4a$ attains the largest quadratic certificate within that space. The [proof](Geometry.lean) requires exactly the normal equations against $a$ and the competitor $h$. Those equations must hold on the law being analyzed. A fit on the same labels does not establish transfer.

## Replay and scope

The results cover additive **binary logits** on the stated table. They do not establish a multiclass update, arbitrary network retraining effect or held-data gain from adaptively learned directions. Reuse on a new distribution requires its own moment, power and uncertainty checks.

Run `bash proof.sh` with Lean 4.23.0 and matching Mathlib on the local search path. The [audit](audit.log) verifies 78 theorems with warnings treated as errors. [Bernoulli](Bernoulli.lean), [Curvature](Curvature.lean) and [Table](Table.lean) establish the loss bounds. [Steps](Steps.lean), [Robust](Robust.lean) and [Selection](Selection.lean) cover step and direction selection. [Uncertainty](Uncertainty.lean) and [Shift](Shift.lean) cover finite uncertainty assumptions.
