# How much does a gate update move the whole forecast?

A large change in how often a model copies can have a tiny effect on its predictions. If the decoder and memory give the same probabilities to every word, changing the gate does nothing. How can we quantify the cases in between?

[Lean proof](CueFiniteFisher.lean) · [Compiler and axiom audit](CueFiniteFisher.audit)

## The information in one gate

Fix a prefix. Let $p$ and $c$ be two probability distributions on the finite union of their supports. Either may assign zero to a word. For an interior copy share $0<g<1$, define

$$
q_i(g)=(1-g)p_i+gc_i,\qquad v=g(1-g),\qquad
r_i=\frac{gc_i}{q_i(g)}.
$$

Imagine choosing the component first and then drawing the word. The prior probability of choosing memory is $g$. Having observed word $i$, the posterior probability is $r_i$. Under the model's own word distribution, $\mathbb E_q r=g$. For $g=\sigma(t)$, differentiating with respect to the **logit** gives

$$
\frac{\partial}{\partial t}\log q_i(\sigma(t))
=\frac{v(c_i-p_i)}{q_i(g)}=r_i-g.
$$

Its expected square is the Fisher information for that logit. The law of total variance splits the uncertainty in the original binary choice.

$$
I_t=\mathbb E_q[(r_i-g)^2],\qquad
I_t+\mathbb E_q[r_i(1-r_i)]=v.
$$

Identical components give $I_t=0$. Disjoint supports give $I_t=v$ because the observed word identifies the component. With partial overlap, the amount left uncertain after observing the word is exactly the second term.

## A finite change of share

Keep both components fixed and replace $g$ by $h\in[0,1]$. Write $a_i=q_i(h)$ and $b_i=q_i(g)>0$. Linearity in the **share** gives an exact identity for Pearson divergence.

$$
\frac{a_i-b_i}{b_i}=\frac{h-g}{v}(r_i-g),
\qquad
\chi^2(a\Vert b)=\sum_i\frac{(a_i-b_i)^2}{b_i}
=\left(\frac{h-g}{v}\right)^2 I_t.
$$

In particular, $I_t/v^2$ is the Fisher information in the share coordinate. A finite logit difference cannot simply replace $(h-g)/v$ in this identity.

Natural logarithms give $0\le D(a\Vert b)\le \chi^2(a\Vert b)$. For the upper bound, multiply $\log u\le u-1$ by $a_i$ at $u=a_i/b_i$ and sum. Normalization cancels $\sum_i(a_i-b_i)$. A zero new probability contributes zero under the usual convention.

## When half the Pearson divergence is accurate

If each $|a_i/b_i-1|\le\varepsilon<1$, the proof gives

$$
\frac{\chi^2(a\Vert b)}{2(1+\varepsilon)}
\le D(a\Vert b)\le
\frac{\chi^2(a\Vert b)}{2(1-\varepsilon)}.
$$

To see the factor of two, set $\phi(u)=u\log u-u+1$ for $u>0$. Both $(u-1)^2-2\phi(u)$ and $2\phi(u)-(u-1)^2/u$ vanish at one and are nondecreasing. Their derivatives are $2(u-1-\log u)$ and $u^{-2}-1-\log(u^{-2})$, each nonnegative. The order of the two quadratic bounds therefore reverses at one.

$$
\frac{(u-1)^2}{\max(1,u)}\le 2\phi(u)\le
\frac{(u-1)^2}{\min(1,u)}.
$$

Weight by $b_i$ and sum at $u=a_i/b_i$. This condition controls relative changes even on rare words. Small average change alone need not satisfy it.

## Numerical check

Take $p=(0.8,0.2)$ and $c=(0.2,0.8)$. Moving the copy share from $0.25$ to $0.30$ changes the forecast from $(0.65,0.35)$ to $(0.62,0.38)$. Here $I_t\approx0.05563$, $\chi^2\approx0.003956$ and the largest relative change is $3/35$. The resulting KL interval is $[0.001821,0.002164]$ nats, rounded outward. Direct evaluation gives $0.001954$ nats.

## Scope

Lean 4.23.0 with Mathlib v4.23.0 checks 25 statements, including the logit derivative, variance decomposition, exact Pearson identity and global and local KL bounds. The numerical example is separate. These are applications of standard probability and information theory. The expectation uses the model's distribution at a fixed prefix. Held text has its own empirical word frequencies. Forecast movement alone establishes neither a predictive gain nor an optimizer advantage.
