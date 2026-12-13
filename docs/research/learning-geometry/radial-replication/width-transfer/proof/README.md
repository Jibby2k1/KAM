# From a negative attention weight to a change in prediction

An attention head can move substantially while predicted probabilities stay fixed. For example, adding the same number to every logit leaves every softmax probability unchanged. The relevant quantity here is the **range of the logit changes**. The result below works for every finite, nonempty vocabulary.

## A bound that ignores common shifts

Let the original logits be $z_i$ and the new logits be $v_i$. Put $\delta_i=v_i-z_i$ and choose any bounds $a\le\delta_i\le b$. Write $d=b-a$. Let $P$ and $Q$ be the respective softmax distributions. For any target token $t$, use the natural log loss $\ell_z(t)=-\log P_t$.

The log partition function is $A(z)=\log\sum_i e^{z_i}$. Every exponential in the sum changes by a factor between $e^a$ and $e^b$. Summing and taking logs gives $a\le A(v)-A(z)\le b$. Subtracting the target logit change gives the tighter target-specific result

$$
a-\delta_t \le \ell_v(t)-\ell_z(t) \le b-\delta_t.
$$

Consequently $|\ell_v(t)-\ell_z(t)|\le d$. A common shift has $d=0$ and changes no target loss. For example, logit changes from 4.99 to 5.01 across tokens give a bound of 0.02 nats per token, despite the large common shift.

## A quadratic information bound

Averaging the target loss change under the original model gives the relative entropy $D(P\Vert Q)$. Lean verifies nonnegativity, the linear upper bound $D(P\Vert Q)\le d$, and a second bound

$$
D(P\Vert Q)+D(Q\Vert P)\le d^2.
$$

To see why, $\log u\le u-1$ at $u=Q_i/P_i$ gives $P_i-Q_i\le P_i\log(P_i/Q_i)\le P_i d$. Since the probabilities in each distribution sum to one, the common shift in log probability ratios cancels in the symmetric sum. Thus

$$
D(P\Vert Q)+D(Q\Vert P)
= \sum_i (P_i-Q_i)(b-\delta_i)
\le \sum_i P_i d^2 = d^2.
$$

Here $0\le b-\delta_i\le d$ is essential. At $d=0.02$, the symmetric bound is 0.0004 nats. This quadratic bound concerns a change in the predictive distribution. The realized loss change on a particular paper can have either sign.

## Applying it to a clamped head

In the [signed-weight derivation](../../subtract/proof/README.md), $x$ is the current token's value and $y$ is the conditional mean of the earlier values. If the effective current weight is $p$, the signed row gives $h=y+p(x-y)$. The clamped row gives $h'=y+\max(0,p)(x-y)$. The distance is exactly $\max(0,-p)\|x-y\|$.

Fix the rest of the computation and let the readout map this head output to the logits at a target position. Suppose there is a shared shift $s$ and a constant $L$ such that every logit change satisfies $|\delta_i-s|\le L\|h'-h\|$. Choosing the lower and upper endpoints of that interval, the previous bounds apply with

$$
d=2L\max(0,-p)\|x-y\|.
$$

This separates the magnitude of the negative weight, the separation between values, and how much the downstream model amplifies a change. No explicit vocabulary size or hidden width appears. The value distance and readout sensitivity can both depend on width. The theorem assumes the readout bound for the particular pair of states. It establishes no numerical value for $L$, no ordering between widths, and no advantage from retraining. Applying the single-row statement to simultaneous changes at multiple heads or layers would require an additional bound on their combined effect.

## Verification

[Stability.lean](Stability.lean) uses exact real arithmetic. The [axiom audit](audit.log) reports only `propext`, `Classical.choice` and `Quot.sound` for all 14 theorems. To repeat the check with Lean and Mathlib 4.23.0, run `lake env lean -DwarningAsError=true Stability.lean`.
