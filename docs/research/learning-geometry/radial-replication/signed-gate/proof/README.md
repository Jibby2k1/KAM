# How a closed gate can start learning

One head starts with the local prediction. Its trainable scalar can still get a gradient. What matters is whether moving toward the other head output changes the downstream loss to first order.

## The first step

Hold every other parameter fixed. Stack all positions and examples sharing this scalar into a single vector. Let $x$ be the local attention output and $y$ the alternative computed from the same input. In one arm $y$ uses full attention. In the control it uses only the current position. The gate acts before the output projection.

$$
h(s)=x+\tanh(s)(y-x).
$$

At zero, $h(0)=x$. For $|s|\le 1$, the [proof](Gate.lean) uses the exponential remainder to obtain

$$
|\tanh(s)-s|\le 2s^2,
\qquad
\|h(s)-x-s(y-x)\|\le 2s^2\|y-x\|.
$$

Consequently $h'(0)=y-x$. For any linear readout $A$, its derivative with respect to the scalar at zero is $A(y-x)$. These statements require no assumption on training data.

## When does the loss fall?

Let $L$ include the subsequent layers and scalar loss on a fixed batch. Suppose for $|u|\le 1$ and some $M\ge 0$ we have

$$
|L(x+u(y-x))-L(x)-ug|\le Mu^2.
$$

This is an explicit smoothness assumption in one direction. For differentiable losses in Euclidean coordinates, $g$ is the gradient dotted with $y-x$, including the contributions from every position. Opposing contributions can cancel even when individual differences are large.

For $|s|\le 1/3$, the proof bounds $|\tanh(s)|$ by $3|s|$. Using the previous two bounds gives

$$
|L(h(s))-L(x)-sg|\le (9M+2|g|)s^2.
$$

The derivative is therefore $g$. A positive gradient initially favors a negative coefficient, which moves away from the alternative. A negative gradient favors moving toward it.

For $g\ne0$, take the single scalar step $s=-\eta g$ with $\eta>0$, $|\eta g|\le 1/3$ and $\eta(9M+2|g|)<1$. The change in loss is at most $-\eta g^2[1-\eta(9M+2|g|)]<0$.

## Scope and verification

This sufficient condition concerns one exact scalar step on the same loss with everything else frozen. The smoothness hypothesis is assumed for the nonlinear loss. The proof gives no guarantee for joint AdamW updates, generalization, finite precision or the sign of the measured gradient.

[Gate.lean](Gate.lean) uses the epsilon-delta definition of a derivative at zero in linear remainder form. For every positive tolerance, the remainder norm must be less than that tolerance times $|s|$ for all sufficiently small nonzero $s$. Run `lake env lean -DwarningAsError=true Gate.lean` with Lean and Mathlib 4.23.0. The [axiom audit](audit.log) covers all ten theorems and reports only `propext`, `Classical.choice` and `Quot.sound`.
