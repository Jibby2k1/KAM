# What a projected hinge can change in attention

**Count the distinct scores in one row.** Above the variance cutoff, two score levels leave the attention probabilities exactly unchanged. Three or more levels change the probabilities at every nonzero amplitude, in a way no global rescaling of that row can reproduce. Yet a finite tanh amplitude preserves the ranking, and at zero amplitude the first derivative of Shannon entropy vanishes.

These results concern one application at fixed, finite scores. They say which changes are available to the row. Whether they help the model predict is a separate question.

## The rule

Keep only unmasked keys. Let $z_i$ be their raw scores and $w_i$ their original softmax weights. Center with the original attention distribution.

$$
\mu=\sum_i w_i z_i,\qquad x_i=z_i-\mu,\qquad g_i=\max(x_i,0).
$$

Write $V=\sum_i w_i x_i^2$ and $B=\sum_i w_i g_i^2$. The implemented rule uses $\tau=10^{-20}$ and

$$
b=\begin{cases}B/V & V>\tau,\\ 0 & V\le\tau.\end{cases}
\qquad r_i=g_i-bx_i,\qquad z_i'=z_i+a r_i,\qquad a=\tanh(t).
$$

The final attention is the softmax of $z'$. [Row.lean](Row.lean) proves $0\le b\le1$, and that two softmax rows coincide exactly when the scores differ by a common additive constant. All weights on the visible keys are strictly positive. Zero variance forces every visible score to equal the mean and every edit to vanish.

## Why two levels disappear

Suppose any number of keys share a low score $l$ or a high score $h$. Let $p$ be the total softmax mass at $l$, $q$ the mass at $h$ and $\Delta=h-l>0$. Both masses are positive and $p+q=1$. The following table pools the keys without changing the weighted calculation.

| Score | Pooled weight | Centered score | Positive part | Residual when $V>\tau$ |
|---|---:|---:|---:|---:|
| Low | $p$ | $-q\Delta$ | $0$ | $pq\Delta$ |
| High | $q$ | $p\Delta$ | $p\Delta$ | $pq\Delta$ |

The variance is $pq\Delta^2$. Only the high level contributes to $B$, giving $qp^2\Delta^2$. Above the cutoff the fitted slope is therefore **the mass at the low level**, $b=p$. Subtracting $bx_i$ leaves exactly the same $pq\Delta$ at each key. The scores move together by $a p q\Delta$, which softmax cancels. [Levels.lean](Levels.lean) proves the identities for arbitrary repetitions.

### The numerical guard is a real exception

At or below the cutoff $b=0$, even at exact equality. The low score stays put and the high score moves by $a p\Delta$. For exactly two levels the row is unchanged **if and only if** $a=0$ or $V>\tau$.

For example, take scores $0$ and $10^{-10}$. Then $0<V=pq\,10^{-20}\le10^{-20}$. Every nonzero amplitude changes the exact real probabilities. A floating-point implementation may round a change this small away. [Guard.lean](Guard.lean) proves the example in real arithmetic. The proof models the selected branch of the guarded quotient. It makes no promise about floating-point rounding, underflow, saturation or the treatment of fully masked rows.

## How a third level escapes

An affine score map would multiply every gap by the same number. Choose a minimum $u$, an interior score $v$ and a maximum $w$. For any map $f$ compare the two adjacent slopes after clearing denominators.

$$
D(f)=(v-u)(f(w)-f(v))-(w-v)(f(v)-f(u)).
$$

Every affine map has $D=0$. Strict positivity of the attention weights places $\mu$ strictly between $u$ and $w$. The hinge $f(s)=\max(s-\mu,0)$ gives

$$
D(f)=
\begin{cases}
(v-u)(w-\mu) & v\le\mu,\\
(w-v)(\mu-u) & v\ge\mu.
\end{cases}
$$

Both expressions are positive. Subtracting the fitted linear term leaves this contrast unchanged. The adjusted row has contrast $aD(f)$, which is nonzero whenever $a\ne0$. [Bend.lean](Bend.lean) proves that no softmax of $kz$ for any real $k$ equals the adjusted attention. The argument includes both branches of the cutoff.

### Worked example

Take $L=\log 2$ and scores $(0,L,2L)$. The original probabilities are $(1,2,4)/7$. Here $\mu=10L/7$, the centered scores are $(-10,-3,4)L/7$, and $b=64/182=32/91$. At $a=1/2$ the first gap shrinks to $75L/91$ while the second grows to $101L/91$.

| Key | Original probability | Edited probability |
|---|---:|---:|
| Low | 14.29% | 15.17% |
| Middle | 28.57% | 26.86% |
| High | 57.14% | 57.97% |

The displayed decimals illustrate the formulas. Both outer keys gain at the expense of the middle key.

## Two limits on this flexibility

**The ranking stays fixed.** For a gap $\delta=z_j-z_i\ge0$, the hinge increment and $b\delta$ both lie in $[0,\delta]$. Their difference has magnitude at most $\delta$. Consequently

$$
|(z'_j-z'_i)-\delta|\le |a|\delta.
$$

[Order.lean](Order.lean) proves the bound, tie preservation and preservation of strict order for $|a|<1$, including every finite real tanh parameter. At fixed scores, changing this amplitude cannot change which keys rank highest.

**The initial Shannon entropy slope vanishes above the cutoff.** The hinge satisfies $x_i g_i=g_i^2$, so $\sum_i w_i x_i r_i=B-bV$. For $H(a)=-\sum_i w_i(a)\log w_i(a)$ with $w(a)=\operatorname{softmax}(z+a r)$, [Entropy.lean](Entropy.lean) differentiates the finite sums to obtain

$$
H'(0)=-\sum_i w_i x_i r_i=
\begin{cases}0 & V>\tau,\\-B & V\le\tau.\end{cases}
$$

The projection removes the first-order change in Shannon entropy at the starting row. It need not preserve entropy at finite amplitude. This directional derivative does not imply zero gradient of the prediction loss. Changes to earlier layers, keys or queries can also change the underlying score order.

## Verification

Use Lean 4.23.0 with built Mathlib v4.23.0 and dependencies on LEAN_PATH. Run **bash proof.sh** here, optionally setting LEAN_BIN to the executable. The [script](proof.sh) treats warnings as errors and checks all 54 theorem names against the [axiom audit](audit.log). Only propext, Classical.choice and Quot.sound are permitted.
