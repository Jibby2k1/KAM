# A coordinate choice can protect a signal or erase it

Two inputs can change scale while their product stays the same. We asked a model to predict from that product and a history sign. The full quadratic learned a nearly correct product coefficient. It also learned small squared terms. Multiplying one input by four amplifies its square by sixteen, enough to spoil predictions.

**Refitting without squares reduced rescaled excess loss from 215.33 to 16.54 millinats with SGD and from 247.75 to 26.73 with Adam.** Removing two other terms gave little protection. When we rotated the same examples 45°, the sign interaction moved entirely into the squared terms. Removing them then cost more than 106 millinats even on the training distribution.

![Geometry, five training checkpoints and paired intervals. Removing squares helps with reciprocal scaling and hurts after rotation or when a square is predictive.](offdiag.png)

## Which model predicted best?

Each pair below shows SGD / Adam. Lower is better. Entries are average binary log loss above the true conditional entropy, in millinats per example at update 512. The target logit is $xy+0.6h$. The model chooses between two fixed keys $+1/2$ and $-1/2$, so their score difference is exactly its scalar query. All readouts include an intercept.

| Model | Training range | Larger inputs | Reciprocal rescaling |
|---|---:|---:|---:|
| Full learned quadratic | 5.31 / 8.68 | 8.01 / 10.11 | 215.33 / 247.75 |
| Learned without squares | 4.95 / 8.35 | 2.76 / 5.56 | 16.54 / 26.73 |
| Learned without $xh,yh$ | 4.78 / 7.54 | 7.50 / 9.84 | 205.99 / 258.34 |
| Direct polynomial | 4.71 / 6.30 | 3.57 / 5.59 | 177.65 / 336.96 |
| Direct without squares | 4.31 / 5.39 | 2.37 / 2.89 | 20.18 / 25.80 |
| Direct without $xh,yh$ | 3.48 / 4.75 | 2.94 / 4.78 | 169.63 / 326.75 |
| Affine dot | 114.80 / 114.98 | 612.09 / 612.32 | 125.89 / 126.63 |
| Supplied $x,xy,h$ | 2.39 / 3.06 | 1.42 / 1.75 | 11.15 / 14.58 |
| Supplied $xy,h$ | **1.79 / 2.27** | **1.13 / 1.37** | **1.79 / 2.27** |

The primary test passed. The learned model without squares recovered the product coefficient in 508/512 SGD and 478/512 Adam streams. The full model recovered it in 508 and 477. The coefficient alone gave little indication of the rescaling failure. The direct polynomial also benefited from removing squares. None of the three panels showed the required advantage of the learned restricted model over either supplied product or over the directly fitted restricted basis across both optimizers. The simplest supplied model knows the sufficient variables in advance and is exactly invariant to reciprocal rescaling.

Both negative controls passed. On the native distribution, when the truth depended on a square, removing squares cost 33.03 / 31.26 millinats. After a 45° rotation of the binding task it cost 109.63 / 106.23. The direct fits reproduced both harms. The result supports a coordinate-specific inductive bias for this synthetic two-key problem. It leaves open whether a model can learn which axes deserve that restriction.

## Why a rotated interaction disappears

The signal in the original coordinates is $xy$. Rotate the input by 45° and call the new coordinates $u=(x+y)/\sqrt2$ and $v=(y-x)/\sqrt2$. The samples and their labels are identical. Only their representation changes.

$$
xy=\frac{u^2-v^2}{2},\qquad uv=\frac{y^2-x^2}{2}.
$$

Removing $u^2,v^2$ now removes both terms in the signal. Fix the history sign $h$. The remaining logit has the form $q=a+bu+cv+duv$, with the terms involving $h$ absorbed into the coefficients. On the four sign flips of any fixed magnitudes, the average of $s t\,q(sx,ty)$ for $s,t\in\{-1,1\}$ is zero. The required logit $xy+0.6h$ has contrast $xy$. Orthogonality then gives

$$
E_{s,t}\left[(q(sx,ty)-stxy-0.6h)^2\right]
=(xy)^2+E_{s,t}\left[(q(sx,ty)-0.6h)^2\right]\ge (xy)^2.
$$

Here $q(sx,ty)$ includes the rotation. A second control uses a genuine square signal $x^2-13/12+0.6h$ in the original coordinates. At fixed $y,h$ the model without squares is affine in $x$. Over four equally weighted values $\pm x,\pm z$, its mean squared logit error is at least $(x^2-z^2)^2/4$.

## How much information disappears?

For fixed positive magnitudes and $h$, write $p=\sigma(0.6h+xy)$ and $n=\sigma(0.6h-xy)$. The four sign combinations have probabilities $p,n,n,p$. Write $m=(p+n)/2$ and $H$ for binary entropy in nats. The softplus tangent at the log odds of $m$ bounds the mean log loss below by $H(m)$ whenever the score has zero sign contrast. A constant forecast $m$ attains that bound on the rectangle. The gap above Bayes is exactly the information in sign parity about the label at those magnitudes and history.

$$
I(Y;\operatorname{sign}(xy)\mid |x|,|y|,h)
=E\left[H(m)-\tfrac12 H(p)-\tfrac12 H(n)\right].
$$

On the original distribution this averages to **110.59 millinats**. A single rotated quadratic without squares cannot pick a different constant on every rectangle. Pairing each rectangle with the one where the magnitudes exchange cancels the last $uv$ contribution since $uv=(y^2-x^2)/2$. The softplus tangent at the intercept then shows that the history-only intercept does at least as well as the whole restricted score. The optimal forecast is the pooled conditional mean, about 0.61506 for $h=1$ and its complement for $h=-1$. This sharpens the excess loss floor to **111.46 millinats**. The trained rotated model reached 114.90 / 115.00. Only about 3.44 / 3.54 millinats remained above the best possible restricted prediction.

[Lean proof](DiagonalTrap.lean) · [Compiler and axiom audit](DiagonalTrap.audit) · [Numerical integration](entropy_floor.py). Lean 4.23.0 with Mathlib v4.23.0 verifies 17 statements using only standard axioms. These include the finite sign and exchange inequalities, the square-error bounds and optimality of the constant at a given mean. The extension by averaging over the exchangeable distribution and the numerical values are separate calculations. The information analysis explains the observed rotation failure after the fact.

## How the models were matched

Each factorized score uses an affine skip and eight trainable directions. Let $r=(x,y,h)$, with $h=\pm1$. The unrestricted score is

$$
q(r)=\beta^\top(1,r)+r^\top M r,\qquad M=\tfrac14 U^\top\operatorname{diag}(c)U.
$$

The factorization trains 36 scalars. In the restricted version we discard $M_{11}(x^2-m)+M_{22}(y^2-m)$ on every update, with $m=E[x^2]=E[y^2]=13/12$ on the training law. The constant contribution remains in the intercept. A matched control discards the two terms in $xh,yh$ instead. Each restriction leaves seven distinct polynomial directions. We repeat the three fits with directly parameterized polynomial coefficients, using nine, seven and seven parameters. All six include $xy$ in the original coordinate experiment and $uv$ in the rotated experiment. A simple affine fit and two supplied-product controls provide additional references.

Each law uses 512 independent streams paired across all 15 heads and both optimizers. Training uses 512 minibatches of 32 sampled labels per stream. SGD uses 0.4 and Adam uses 0.04. Each input sign is independent and fair. The magnitudes of $x,y$ are independent uniforms on $[0.5,1.5]$ in training. Test panels use the same distribution, larger magnitudes on $[1.6,2.4]$, and reciprocal rescaling $(4x,y/4)$ of the original distribution. We integrate against the true probabilities over all signs and order-12 Gauss–Legendre nodes for each magnitude.

The 56 final paired contrasts use 3.5 standard errors at 511 degrees of freedom, conservative for a Bonferroni 95% family target. The primary comparison requires both optimizers to clear gains of 20 millinats at the lower limit over the full and same-size control on rescaled inputs, and over affine dot on all three panels. It also requires no more than five millinats of loss relative to the full model at the confidence limit on native and larger inputs. At least 410 of 512 streams must recover an interaction coefficient between 0.75 and 1.25 on each panel. The comparison concerns prespecified synthetic laws and finite training budgets.

The separate direct-basis test required both rescaled gains over full and over the same-size control to exceed 20 millinats at their lower endpoints for both optimizers. The two negative controls required a cost above five at the lower endpoint for both model families and optimizers. A superiority claim over a product control or restricted direct fit required gains above one at the lower endpoint for both optimizers on that panel. Paired intervals describe uncertainty over training streams under these fixed data laws.

An independent replay checked all final scores and a sample from earlier updates, 97,920 rows in total. Maximum loss disagreement was below $2\times10^{-12}$ millinats. All 56 paired interval calculations agreed within $6\times10^{-14}$. Doubling quadrature order on every 64th final stream changed loss by at most $3.8\times10^{-7}$ millinats. The ten-bin calibration statistic moved by up to 0.0063 in probability units because bin boundaries are discontinuous. It had no role in selection.

[All measurements](OFFDIAG.json) · [Reproduction](REPRODUCE.md) · [Training source](study.py) · [Independent checks](verify_offdiag.py) · [Figure](plot_offdiag.py)
