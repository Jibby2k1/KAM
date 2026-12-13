# What changes when we swap the backward rule?

A head can output exactly the same number under two learning rules and still push its parameters in opposite directions. This happens because the forward value and the local slope play different roles in learning.

## A single attention row

Let $w$ be the original current-token probability, $c$ the learned coefficient after tanh, $x$ the current value and $y$ the mean over earlier values with their conditional probabilities. Define

$$
p=w+c(1-w),\qquad S=y+p(x-y),\qquad C=y+\max(0,p)(x-y).
$$

Consider a row with $p<0$. Clamping gives $C=y$. Perturb the four inputs $(w,c,x,y)$ simultaneously along $(u,v,a,b)$ by a small scalar $t$. The weight becomes

$$
p(t)=p+t\big[(1-c)u+(1-w)v\big]-t^2uv.
$$

Write $d=(1-c)u+(1-w)v$. For sufficiently small changes of either sign the weight stays negative. Lean verifies the derivatives

$$
S'=b+d(x-y)+p(a-b),\qquad C'=b.
$$

The proof expands the signed row exactly through the cubic term and bounds the remainder using the epsilon-delta definition of derivative. The strict inequality matters. At $p=0$ the clamp can have a kink. The code chooses the signed branch at equality.

## What gradient travels backward?

Let $g$ be a fixed incoming linear functional, the loss sensitivity to changes of this row. The signed rule sends back an extra

$$
g(S')-g(C')=u(1-c)g(x-y)+v(1-w)g(x-y)+p\,g(a)-p\,g(b).
$$

This is the difference of the two vector–Jacobian products, evaluated on an arbitrary input perturbation. In particular, the clamp blocks the direct weight and coefficient paths on this row. It still learns through the earlier mean. If $g(x-y)=0$, the two direct scalar paths make no difference even with a negative weight. The coefficient here is already transformed. Going back to a raw parameter or a shared upstream network requires its own chain rule. Changing the forward rule can also change the incoming $g$.

## A case where a surrogate step goes uphill

Take one shared scalar $t$, with $x=5t$, $y=t$, $w=1/10$ and $c=-2/3$. The effective weight is $-1/2$. The signed output is $-t$ and the clamped output is $t$. At zero, both outputs equal zero. For squared error to target one, the same incoming loss derivative of $-2$ gives opposite gradients in $t$.

| Forward output | Ordinary gradient at zero | Gradient from the other rule | Loss after a surrogate step of size $\eta>0$ |
|---|---:|---:|---:|
| Signed | $2$ | $-2$ | $(1+2\eta)^2$ |
| Clamped | $-2$ | $2$ | $(1+2\eta)^2$ |

Both losses start at one. Either swap strictly increases the forward loss for every positive step size in this example. This rules out a universal descent guarantee. It makes no prediction about the outcome of an AdamW run.

## Scope and verification

[Jacobian.lean](Jacobian.lean) covers the local row in a real normed vector space, simultaneous affine input perturbations, and the scalar example. The row and its perturbations are mathematical inputs. The proof does not verify softmax, tanh, the optimizer or finite-precision kernels. The vector–Jacobian comparison holds the incoming functional fixed.

Run `lake env lean -DwarningAsError=true Jacobian.lean` with Lean and Mathlib 4.23.0. The [audit](audit.log) lists all ten theorems and only the standard axioms `propext`, `Classical.choice` and `Quot.sound`.
