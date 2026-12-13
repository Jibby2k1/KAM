# Why a count mixture can give a difficult target a small gradient

Suppose the neural model assigns the observed target probability $p=p(\theta)>0$. The count model supplies a fixed probability $c\ge0$. Use raw probabilities for both. For equal component weights the target losses are

$$
L_N=-\log p,\qquad L_M=-\log\left(\frac{p+c}{2}\right).
$$

## The exact first derivative

For any differentiable probability map,

$$
D L_M=-\frac{Dp}{p+c}
=\underbrace{\frac{p}{p+c}}_{w}D L_N.
$$

With equal component priors, $w$ is the posterior probability that the neural component generated this token. The [direct implementation](../objective.py) computes it as $\operatorname{sigmoid}(-L_N-\log c)$ for $c>0$. For $c=0$ the analytic formula gives $w=1$.

At each forward pass, compute $w$ using the current parameters and freeze it during backpropagation. Lean's `detached` theorem verifies that the resulting weighted neural loss and the mixture loss have the same Fréchet derivative at those parameters. Recompute $w$ at the next pass. Differentiating through $wL_N$ would add $L_N Dw$. The scalar loss reported by the weighted objective can differ from the actual mixture loss.

Averaging per-target gradients preserves the identity. Dividing by the sum of weights changes the scale. Assigning a different token's weight changes the pairing. The result assumes a fixed count model and makes no assertion about a subsequent temperature calibration or the size of an Adam update.

## Why the gradient can vanish on missed targets

Let $z$ be the binary logit in favor of the observed target and $p=\operatorname{sigmoid}(z)$. Then

$$
L_N'=p-1,\qquad L_M'=-\frac{p(1-p)}{p+c}.
$$

For fixed $c>0$, the magnitude of $L_M'$ is less than $p/c$. As $p$ tends to zero the mixture gives an increasingly small correction, while the ordinary gradient tends to $-1$. The ratio matters. If both probabilities are equally tiny, $w$ is still one half. This identifies a mechanism to test for missed learning opportunities.

## Same gradient, different curvature

The binary mixture has second derivative

$$
L_M''=\frac{p(1-p)}{(p+c)^2}(p^2+2pc-c).
$$

It curves downward exactly when $p^2<c(1-2p)$. Holding the weight fixed when taking a second derivative gives $w p(1-p)$ instead, exceeding the true curvature by $pc(1-p)^2/(p+c)^2$ for positive $c$. This distinction matters for any method that differentiates twice through the detached surrogate.

At $p=0.10$, $c=0.50$ and $z=-\log 9$, the weight is $1/6$.

| Objective | First derivative | Second derivative |
|---|---:|---:|
| Ordinary neural loss | −0.90 | 0.09 |
| True mixture loss | −0.15 | −0.0975 |
| Neural loss with weight frozen at this point | −0.15 | 0.015 |

Lean also verifies a strict violation of convexity. For $c=1/2$, the loss at the midpoint of logits $-\log 81$ and $0$ exceeds the mean endpoint loss. Even so, the binary mixture slope stays negative for every finite logit. This example establishes neither a finite local minimum nor a failure of training.

## Reproduction

Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. [Responsibility.lean](Responsibility.lean) contains the derivative identities, scope conditions, bounds and examples. The [axiom audit](audit.log) covers 19 theorems checked with warnings treated as errors. The formal results use exact real arithmetic. They do not certify floating-point execution or the empirical effect of the objective.
