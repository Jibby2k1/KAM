# When can a change to optimizer memory be copied into the weights?

Start two model copies at exactly the same weights. Change the running gradient average in one of them. After the next step, move the other copy’s weights to the same position while leaving its optimizer untouched. The models now make the same prediction on the same input. A single additional training step can separate them again.

![Two models start at zero. One remains there while the other moves by 0.81 at the first subsequent update. With shared zero gradients the gap can persist without decay and vanish under uniform decay.](delay.png)

This is an analytic example. The weight starts at zero **after matching**. One average is 0.9 and the other is zero. Each future gradient is zero. At unit effective step, the next difference is −0.81. With no decay, the following update adds −0.729. Even as these increments shrink to zero, they accumulate to −8.1. The figure uses an exaggerated decay for comparison.

## Deriving the matching edit

Work in a single coordinate of AdamW. Let $g_t$ be the gradient after clipping, $b$ and $c$ the two smoothing factors, $\eta_t$ the learning rate, $d$ the decoupled weight decay coefficient and $t$ the shared step number starting at one. We assume the usual valid ranges, a positive denominator and identical optimizer settings. Write

$$
m_t=bm_{t-1}+(1-b)g_t,\qquad v_t=cv_{t-1}+(1-c)g_t^2.
$$

Fold the two bias corrections into an effective coefficient. Define

$$
q_t=1-\eta_t d,\qquad
a_t=\frac{\eta_t}{(1-b^t)(\sqrt{v_t/(1-c^t)}+\epsilon)},\qquad
w_t=q_t w_{t-1}-a_t m_t.
$$

Suppose the only initial difference is a first moment increment $h$ in the memory copy. Equal weights and equal gradients leave $v_t$ and $a_t$ unchanged. The first moment gap is $bh$. Consequently the unique additive **post-step** edit that brings the control weight to the memory copy’s position is

$$
\delta_t=-a_t b h.
$$

This is coordinatewise. Different coordinates generally have different effective coefficients. Moving the weights before computing the gradient could change that gradient and break the match.

After the edit, the two copies have equal weights and second moments. If the next batch, model state and randomness yield identical gradients, the following weight gap, measured as memory minus position-only, is exactly

$$
w^{M}_{t+1}-w^{P}_{t+1}=-a_{t+1}b^2 h.
$$

It is nonzero whenever $a_{t+1}$, $b$ and $h$ are nonzero. This statement needs just one more shared gradient. An exact match of weights at one time says little about the next update.

## What happens over many steps?

For this section alone, supply the same future gradient sequence to both copies, even after the weights separate. At lag $n$ after the match the moment difference is $b^{n+1}h$. The weight difference is $-K_n h$, where

$$
K_0=0,\qquad K_{n+1}=q_{t+n+1}K_n+a_{t+n+1}b^{n+2}.
$$

For constant effective coefficient $a$ and retention $q$, this gives

$$
K_n=a b^2\frac{q^n-b^n}{q-b}\quad(q\ne b),\qquad K_n=n a b^{n+1}\quad(q=b).
$$

For $0\le b<1$ and $q=1$ the limit is $ab^2/(1-b)$. If $0\le q_j\le r<1$ and $0\le a_j\le A$ for all future steps, the limit is zero. To see the second result, choose $R$ halfway between $\max(r,b)$ and 1. The recurrence with constants $R,A$ bounds the original nonnegative kernel from above. Both powers in its closed form vanish. Positive weight decay alone need not provide this uniform contraction when the learning rate approaches zero.

## Where feedback enters

Use a prime for the memory copy and $\Delta$ for prime minus control. Incoming moment and weight differences are $\Delta m,\Delta w$. Denote the updated first moment by $m^+$. With shared retention and potentially different gradients and effective coefficients,

$$
\Delta w^+=q\Delta w-ab\Delta m-a(1-b)\Delta g-(a'-a)(m')^+.
$$

The last two terms give a one-step error bound by summing their absolute values. Once weights differ, gradients and denominators can both change. In particular, use $q=a=a'=1$, $b=0.9$ and a fixed denominator. At a gap of −0.81 with moment difference 0.81, a gradient difference of $20(-0.81)$ gives the next gap **+0.081**. This sign reversal is an example with supplied fixed scaling and changing gradients. It does not require an actual AdamW training run to keep its second moment fixed.

No sign of a prediction loss follows from a parameter gap alone. The scalar equalities use exact real arithmetic. Finite-precision replays should compare the actual matched weights, first and second moments, and next gradients separately before interpreting a later performance difference.

## Verification

[Delay.lean](Delay.lean) checks 18 statements, including the exact matching edit, delayed separation, feedback identity, absolute error bound, recurrence, closed forms, limits and sign reversal. The [audit](Delay.log) records only standard axioms. Run `sh verify.sh` with Lean 4.23.0 and Mathlib 4.23.0 on the search path. [plot.py](plot.py) uses exact rational arithmetic to compare the plotted recurrence with the closed form before rendering.
