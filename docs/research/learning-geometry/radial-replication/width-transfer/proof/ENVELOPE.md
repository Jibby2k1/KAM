# The exact worst case for a fixed logit range

How far can the model's predictive distribution move if we know only the range of the logit changes? Two tokens suffice to reach the worst case, even if the original problem allows a large vocabulary.

Write $P=\operatorname{softmax}(z)$ and $Q=\operatorname{softmax}(v)$. Suppose $a\le v_i-z_i\le b$ for each token, and put $d=b-a$. For natural logarithms, [Lean verifies](Envelope.lean) that

$$
J=D(P\Vert Q)+D(Q\Vert P)
\le d\frac{e^{d/2}-1}{e^{d/2}+1}
\le \frac{d^2}{4}.
$$

The first bound is exact for every $d\ge0$. The second is the [best uniform quadratic approximation from above](TIGHT.md). For example, at $d=4$ the exact maximum is about 3.0464 nats, while the quadratic estimate gives 4 nats.

There is a companion bound for any set $A$ of tokens, such as all valid spellings of an answer that use a single token.

$$
|P(A)-Q(A)|\le \frac{e^{d/2}-1}{e^{d/2}+1}.
$$

For $d=0.02$, the probability of any such event changes by at most about half a percentage point. The bound applies to one predictive distribution. A sequence of dependent predictions requires additional analysis.

## Connection to earlier work

For positive softmax distributions, the range of the changes equals the range of the log probability ratios because normalization adds only a common shift. This is the Hilbert projective distance on the probability simplex. The event bound agrees with the sharp total variation result of [Samuel N. Cohen and Eliana Fausti](https://arxiv.org/abs/2309.02413), using the maximum event probability difference as our convention for total variation. Here we formalize the finite softmax case, use the event bound to control the sum of the two KL divergences, and give an attaining pair. No priority claim is intended.

## Where the constant comes from

Choose $A$ to contain the tokens that lost or kept probability, so $P_i\ge Q_i$ there. Write $B$ for the complement, $p=P(A)$, $q=Q(A)$ and $t=p-q$. Then $t$ is the total variation distance, the probability mass that moved.

The [centering identity](TIGHT.md) works with any shared shift. Use $b$ and write $\delta_i=v_i-z_i$ to obtain

$$
J=\sum_i(P_i-Q_i)(b-\delta_i)\le d\,t.
$$

Every term on $B$ is nonpositive, and on $A$ the factor $b-\delta_i$ is at most $d$.

The softmax normalizers cancel in the following pairwise odds ratio. For every $i\in A$ and $j\in B$,

$$
\frac{P_i Q_j}{Q_i P_j}=e^{\delta_j-\delta_i}\le e^d.
$$

Multiply through and sum over both indices. The result is $p(1-q)\le e^d q(1-p)$. Since $p(1-q)=t+q(1-p)$ and $4q(1-p)\le (1-t)^2$, we obtain

$$
4t\le(e^d-1)(1-t)^2,\qquad
(1+t)^2\le e^d(1-t)^2.
$$

Both $1+t$ and $1-t$ are nonnegative. Taking square roots gives $t\le(e^{d/2}-1)/(e^{d/2}+1)$. The same odds argument works for any event, reversing the roles of $P$ and $Q$ when necessary.

## An example that attains equality

Take $z=(d/2,0)$ and $v=(0,d/2)$. The two logit changes are $-d/2$ and $d/2$, so their range is exactly $d$. The probabilities exchange places. The first token loses $(e^{d/2}-1)/(e^{d/2}+1)$ in probability, and the symmetric divergence equals $d$ times that amount. The theorem `binary_attains` proves equality in the divergence bound for every nonnegative range.

## Interpreting an attention intervention

For a signed current-token weight $w$, current value $x$ and earlier conditional mean $y$, [clamping moves the head](../../subtract/proof/README.md) by $\max(0,-w)\|x-y\|$. Suppose the readout changes each logit by at most $r=L\max(0,-w)\|x-y\|$ after subtracting a common shift. Then $d\le2r$ and the theorem `readout_envelope` gives

$$
J\le 2r\frac{e^r-1}{e^r+1}.
$$

This requires a justified readout sensitivity bound or direct measurements of logit changes. The exact worst case ranges over possible logits. The proof does not assert that a particular trained model reaches it, or that the loss on a given target improves.

## Verification

[Envelope.lean](Envelope.lean) imports [Tight.lean](Tight.lean), which imports [Stability.lean](Stability.lean). With Lean and Mathlib 4.23.0, run these commands from the proof directory.

```sh
lake env lean -DwarningAsError=true --root=. -o Stability.olean Stability.lean
lake env sh -c 'LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true --root=. -o Tight.olean Tight.lean'
lake env sh -c 'LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true Envelope.lean'
```

The [audit](envelope.log) covers eight additional theorems. Every one reports only `propext`, `Classical.choice` and `Quot.sound`.
