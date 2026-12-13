# When does negative self-attention help?

Hold one head and one token position fixed. Let $v$ be the current value and $h$ the mean of earlier values after renormalizing their attention weights. Ordinary attention assigns self mass $w$ and returns $m=(1-w)h+wv$. In [the signed update](../residual.py), the learned scalar $c$ changes the output to

$$
m+c(v-m)=h+r(v-h),\qquad r=w+c(1-w).
$$

Since $w,c\le 1$, we have $r\le 1$. When $r<0$, the head moves **past the earlier mean, away from the current value**. At the first position $w=1$, so $r=1$ and the choice of $h$ has no effect.

## What clamping removes

Write $x=h+r(v-h)$ and $p=h+\max(0,r)(v-h)$. For every point $z$ on the segment from $h$ to $v$,

$$
\|x-p\|^2+\|p-z\|^2\le\|x-z\|^2.
$$

Thus $p$ is the unique closest point on this segment. With $u=\max(0,-r)$, clamping removes exactly $u^2\|v-h\|^2$ in squared displacement. This holds in any real normed space because all three points lie on a line. The segment fixes the relative weights of earlier tokens. A model allowed to change those weights may reach different points.

## The exact threshold for squared error

For a fixed target $y$ in finite Euclidean coordinates let $D=\|v-h\|^2$ and $A=\langle v-h,h-y\rangle$. Expanding the squares gives

$$
\|p-y\|^2-\|x-y\|^2=u(2A-uD).
$$

For $D>0$, a signed step wins exactly when $0<u<2A/D$. A positive step of size $2A/D$ ties, and larger steps hurt. If $D=0$, both outputs coincide. Alignment alone cannot guarantee improvement.

For example, take $h=0$, $v=1$ and $y=-0.25$. At $u=0.25$ the signed output lands exactly on the target. At $u=0.50$ it ties clamping. At $u=0.75$ its squared error is four times as large as clamping's.

This is a fixed-row, exact-real calculation. The earlier conditional mean is supplied as an assumption. The proof does not verify the floating-point softmax, identify a hidden-state target, or predict next-token log loss after downstream layers or retraining. The same derivation applies to either causal window.

## Verification

[Projection.lean](Projection.lean) contains the nine theorems. Run `lean -DwarningAsError=true Projection.lean` in a Lean 4.23.0 environment with matching Mathlib. The [axiom audit](audit.log) lists only `propext`, `Classical.choice` and `Quot.sound`.
