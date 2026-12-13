# When does moving the logits improve a prediction?

Suppose two tokens initially have equal probability. Add $\log 3$ to the true token’s logit and leave the other alone. The true token now gets probability 0.75. We save $\log(0.75/0.5)\approx 0.405$ nats. The initial slope predicts a larger saving of $\tfrac12\log 3\approx 0.549$ nats. Where did the remaining 0.144 go?

## Exact accounting for a finite change

Let $p=\mathrm{softmax}(z)$, $q=\mathrm{softmax}(z+d)$ and $y$ be the true token. For a finite vocabulary the new probabilities are $q_i=p_i e^{d_i}/Z$ with $Z=\sum_i p_i e^{d_i}$. The saving is old loss minus new loss.

$$
\log(q_y/p_y)=
\underbrace{d_y-\sum_i p_i d_i}_{\text{alignment}}
-\underbrace{D_{\mathrm{KL}}(p\Vert q)}_{\text{cost}}.
$$

Indeed, averaging $\log(p_i/q_i)=\log Z-d_i$ under $p$ gives the cost. It is nonnegative by $\log x\le x-1$ applied to $q_i/p_i$. In the example this cost is exactly $\tfrac12\log(4/3)$. Even positive alignment can leave a loss if the cost exceeds it.

## Group and token

For the rare or common group $S$ containing $y$, put $a=p(S)$ and $b=q(S)$. The same saving splits as

$$
\log(q_y/p_y)=\log(b/a)+\log\frac{q_y/b}{p_y/a}.
$$

The first term scores the group. The second scores the actual token within it. A gain on the first can coexist with damage on the second.

[Gradient.lean](Gradient.lean) verifies both identities, the softmax transformation and nonnegativity for real arithmetic with positive probabilities. The [Lean audit](gradient.log) checks ten statements with warnings treated as errors. These results apply to any realized logit difference. They leave how training produced that difference and how well it transfers to measurement.
