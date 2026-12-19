# Which changes to the keys can attention detect?

**Adding the same vector to every key leaves attention weights unchanged** in ordinary dot attention and in the projected hinge defined here. This holds in real arithmetic for each fixed, nonempty set of allowed positions. A shared key bias can therefore change even when the head reads exactly the same information.

## One row, two keys

Suppose the scores of two allowed keys are $0$ and $\log 2$. Their exponentials are $1$ and $2$, so their probabilities are $1/3$ and $2/3$. Add $5$ to both scores. The exponentials become $e^5$ and $2e^5$. Normalizing cancels the common factor. The probabilities stay at $1/3$ and $2/3$.

The same reasoning works for any number of keys. For a 16-dimensional head, a query $q$ assigns score $z_i=q^\top k_i/4$ to key $k_i$. After adding $b$ to every key,

$$
z'_i = q^\top(k_i+b)/4 = z_i + c, \qquad c=q^\top b/4.
$$

Each query may get a different $c$. Within a row the shift is constant. Masked positions keep zero weight.

## Why a nonlinear correction preserves this symmetry

The projected hinge first computes ordinary masked softmax probabilities $p_i$. It measures each score relative to their weighted mean, then keeps the positive part.

$$
x_i=z_i-\sum_j p_j z_j, \qquad g_i=\max(x_i,0).
$$

All sums here run over the allowed positions. Since the weights sum to one, adding $c$ increases the mean by exactly $c$. Thus $x_i$ and $g_i$ stay fixed. The correction uses

$$
V=\sum_i p_i x_i^2, \qquad
\beta=\begin{cases}
\displaystyle\frac{\sum_i p_i g_i^2}{\max(V,\epsilon)} & V>\epsilon, \\
0 & V\leq\epsilon .
\end{cases}
$$

The threshold comparison gives the same result, even at equality. For fixed amplitude $a$, the corrected score $z_i+a(g_i-\beta x_i)$ also shifts by exactly $c$. A final masked softmax cancels it. This derivation uses a hinge applied **after centering**. Applying an arbitrary nonlinearity to raw scores could change the relative weights.

## What the proofs establish

* [Shift.lean](Shift.lean) proves 14 statements about masked probabilities, weighted means, the hinge correction and normalization.
* [Keys.lean](Keys.lean) proves 11 statements about translating keys, reading values and differentiating a loss. In particular, `all_queries` permits a different fixed mask for each query, including a causal mask. With values fixed, `all_values` gives the same weighted sum in every coordinate.
* Under `constant_loss`, a real-valued objective that sees the bias only through those weights is constant in the shared key bias. Its Fréchet derivative with respect to that vector is zero everywhere by `bias_derivative`. This follows from constancy and needs no differentiability assumption on the hinge at zero.

## Limits

A common **value** bias survives weighted averaging. A query bias can change relative scores. A position-dependent transformation applied after adding a key bias can turn the shared vector into different vectors at different positions. A direct penalty on the key bias also falls outside the loss theorem.

The proof concerns the stated equations. Floating-point arithmetic can perturb scores and threshold decisions, and an optimizer with weight decay can move a parameter with zero task gradient. The result gives no error bound for software implementations and no guarantee about learned parameters or generalization.

## Reproduce the audit

Use Lean 4.23.0 and a built Mathlib v4.23.0 with its dependencies on `LEAN_PATH`. Run `bash proof.sh` from this folder. Alternatively, from a compatible Lake project run `lake env bash path/to/proof.sh`. Set `LEAN_BIN` to the Lean executable if needed.

The [checker](proof.sh) compiles both files with warnings treated as errors. It matches all 25 theorem names to their printed axiom reports and permits only `propext`, `Classical.choice` and `Quot.sound`. It removes the temporary build files on exit. No model data are needed.
