# Did the edit help the actual next token?

Take the same prefix and target $y$ before and after an edit, for example changing a clamped head to a signed one. Let $p$ and $q$ be the two predicted distributions and $\delta_i$ the change in the final logit of token $i$. A useful edit must lift the target **relative to what the original model expected**, enough to pay for the change in the distribution.

## Exact accounting

Assume a finite nonempty vocabulary, strictly positive normalized probabilities, and $\log(q_i/p_i)=\delta_i-C$ with one constant $C$. For arbitrary finite softmax logits this follows with $C$ equal to the change in log partition function. Averaging the negative of this relation under $p$ gives $D(p\Vert q)=C-\mathbb E_p\delta$. Substitution gives the saving in next-token loss in nats

$$
-\log p_y-(-\log q_y)
=\underbrace{\delta_y-\mathbb E_p\delta}_{\text{centered target change}}
-D(p\Vert q).
$$

A strict improvement occurs **if and only if** the centered change exceeds the forward KL divergence. A common shift cancels. A positive centered change alone can still lose. For example, take uniform probabilities over three tokens and logit edits $(-1,0.1,1)$. The middle token rises by $0.067$ relative to the old mean, but the KL cost is about $0.301$ nats.

## A sufficient test from the logit range

Suppose $a\le\delta_i\le b$ for every token and write $d=b-a$. Nonnegative reverse KL and the [symmetric bound](../../width-transfer/proof/ENVELOPE.md) give

$$
0\le D(p\Vert q)\le d\frac{e^{d/2}-1}{e^{d/2}+1}\le d^2/4.
$$

For forward KL alone, the quadratic bound improves to **$d^2/8$**. So a centered target change strictly above $d^2/8$ suffices, and either bound can be used when it is smaller. Below a sufficient threshold, use the exact identity.

To see the factor of two, write $D(z,v)$ for KL between the softmaxes of logits $z,v$ and $J$ for the sum in both directions. At midpoint logits $m=(z+v)/2$, the log partition terms cancel to give

$$
D(z,v)=D(z,m)+D(m,v)+J(z,m).
$$

Both half-edits have half the range. Starting with a bound $D\le k d^2$, the identity gives a new coefficient $k/2+1/16$ using $J(z,m)\le d^2/16$. Starting at $1/4$ and iterating gives $1/8+1/(8\cdot 2^n)$. This holds for every $n$, proving $1/8$. Any smaller universal coefficient would bound the symmetric sum by strictly less than the optimal coefficient $1/4$, contradicted by a binary example. Optimality concerns a single quadratic coefficient across all ranges. It does not assert equality for each positive range.

## Scope and reproduction

The calculation uses realized final logits. It needs no linear relationship between [a head displacement](README.md) and logits. It cannot predict the sign of an edit from self mass alone or guarantee that training will help on new texts. Each token has its own distribution and range. Average the per-token quantities when reporting a corpus result.

[Token.lean](Token.lean) verifies the identity, equivalence and bounds, including the binary sharpness argument. Run `sh token.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The script rebuilds the three sibling proof modules before checking this file with warnings treated as errors. [The axiom audit](token.log) lists the dependencies of all fourteen theorems.
