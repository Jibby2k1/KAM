# E712 bounded fixed-key write reach

This proof adds an exclusion certificate for one prespecified query ball. The reference query, positive base weights, finite keys and finite values remain fixed. Query coordinates use a real inner-product norm. Values may live in any real normed vector space.

## Certificate

Let $g(q)=\sum_i p_i(q)v_i$, with normalized $p_i(q)\propto b_i\exp\langle k_i,q\rangle$ and all $b_i>0$. Fix a continuous real-linear output functional $a$ and radius $R\ge0$ around $q_0$. Let $f_i=a(v_i)$, $D_a\ge\max_{i,j}|f_i-f_j|$, $D_K\ge\max_{i,j}\|k_i-k_j\|$, and let $b$ be the query gradient of $a\circ g$ at $q_0$. Then every $\|u\|\le R$ satisfies

$$
a(g(q_0+u)) \ \le\
B_a:=a(g(q_0))+R\|b\|+\tfrac18 D_a D_K^2 R^2.
$$

The first-order support $R\|b\|$ is exact. When $b\ne0$, the increment $u=Rb/\|b\|$ attains it. At zero gradient or radius the support is zero. If $\|a\|>0$ and $y$ is a target write, every query in the ball satisfies

$$
\|y-g(q_0+u)\|\ \ge\ \frac{[a(y)-B_a]_+}{\|a\|}.
$$

The derivative vector is $\sum_i p_i(q_0)f_i(k_i-\sum_j p_j(q_0)k_j)$. The directional second derivative along $q_0+tu$ is the centered moment $\mathbb{E}[(f-\mathbb E f)(x-\mu)^2]$, where $x_i=\langle k_i,u\rangle$ and $\mu=\mathbb E x$. Its absolute value is at most $D_a\,\mathrm{Var}(x)$. If all $x_i$ lie in $[\ell,h]$, then $\mathrm{Var}(x)\le(h-\mu)(\mu-\ell)\le(h-\ell)^2/4$. Lean checks this bound from the nonnegative weighted product $(h-x)(x-\ell)$. A bound on the centered radius or an independently certified upper bound on the actual variance along the segment can be substituted directly. Applying scalar Taylor and then $h-\ell\le D_K\|u\|$ gives the stated coefficient. The coefficient of the nonlinear remainder is a sufficient bound, while sharpness above refers to the linear support.

The E702 local attainability proof gives a sufficient inner region under a bounded right inverse. E712 reuses its softmax derivatives and supplies an outer certificate for a prescribed full query ball. The scalar payload span can be much smaller than the whole value diameter, and the variance bound divides the squared key range by four. Exact arithmetic is used in the statements. An empirical use needs conservative numerical inputs that cover the entire prescribed ball or segment. A failed exclusion leaves reachability undecided. A successful exclusion can coexist with global attainability.

## Exact control

For two scalar keys $0,1$, values $0,1$ and equal positive base weights, $g(q)=e^q/(1+e^q)$. On $|q|\le\log 2$ the maximum write is $2/3$, and the minimum distance to target $4/5$ is exactly $2/15$. The same bank writes $4/5$ at $q=\log 4$. The generic Taylor certificate also separates this target, with the expression $1/2+(\log 2)/4+(\log 2)^2/8<4/5$. Lean checks these conclusions. The rational fixture checks 256 tilted score-moment banks, 40 sharp tangent directions and 1,001 rational exponent points in the scalar ball.

## Replay

Run check.sh with absolute paths to a built Mathlib v4.23.0 checkout, Lean 4.23.0 executable and optional Python 3.11+ executable. It verifies the E712 manifest and inherited E694/E702 file pins, compiles with warnings treated as errors, and replays the axiom audit and exact fixture.
