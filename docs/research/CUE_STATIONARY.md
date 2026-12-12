# Locating a stationary blend from a few averages

[Lean proof](CueStationary.lean) · [Compiler and axiom audit](CueStationary.audit)

Let $a_i,b_i>0$ be two probabilities for the same observed word and set $r_i=(b_i-a_i)/(a_i+b_i)$. Average with fixed nonnegative weights summing to one. A fraction $t$ of the second forecast gives a centered coordinate $z=2t-1$ and a mixture probability $(a_i+b_i)(1+zr_i)/2$. Use the derivative of the mean log score **with respect to the original fraction** $t$ throughout,

$$
D(z)=\mathbb E\!\left[\frac{2r_i}{1+zr_i}\right],\quad
m=D(0)=\mathbb E[2r_i],\quad M=\mathbb E[r_i^2].
$$

Suppose $0\le z<1$, $D(z)=0$, $0<\ell\le m\le h$ and $L\le M\le B$ with $2L>h$. Because $|r_i|<1$, the denominator lies between $1-z$ and $1+z$. The difference between the midpoint and current slopes on each row is $2zr_i^2/(1+zr_i)\ge0$. Multiply this difference by each denominator bound, then average. This gives

$$
(1-z)[m-D(z)]\le 2zM\le (1+z)[m-D(z)].
$$

At stationarity, $(1-z)\ell\le2z B$ and $2zL\le(1+z)h$. Thus

$$
\frac{\ell}{2B+\ell}\le z\le\frac{h}{2L-h},
\qquad t=\frac{1+z}{2}.
$$

## Tightening the upper moment bound

Define the midpoint bonus $J=-\tfrac12\mathbb E\log(1-r_i^2)$ in nats. Jensen’s inequality for the exponential yields

$$
e^{-2J}\le \mathbb E[1-r_i^2]=1-M,
\qquad M\le 1-e^{-2J}\le 2J.
$$

The proof applies the exponential tangent inequality at $-2J$ and sums with normalized weights. Replacing $B=2J$ by $B=1-e^{-2J}$ raises the lower edge of the share interval while leaving its upper edge unchanged.

The Lean file checks this refinement, the coordinate change, denominator and row inequalities, weighted inequalities, and both final coordinate bounds. It assumes a stationary point and the input enclosures. The slope formula follows by differentiation outside this file. Existence, uniqueness and the arithmetic of any particular study require separate checks.

## Numerical illustration

For the previously scored [Peak gate on The Appendix](CUE_OPTIMUM.md) the separate midpoint calculations yield $\ell\approx0.0012932113$, $h\approx0.0021969120$, $L\approx0.0058584046$ and $J\approx0.003155127502$ in natural log units. Substituting before rounding gives two brackets for the same stationary point.

| Upper moment bound | $B$ | Lower share edge | Upper share edge |
| --- | ---: | ---: | ---: |
| Linear $2J$ | 0.006310255004 | 0.546472516036 | 0.615385277026 |
| Jensen $1-e^{-2J}$ | 0.006290387157 | 0.546605615327 | 0.615385277026 |

The tighter bracket is **54.66% to 61.54%** of the way from the learned-feature forecast to the peak forecast, rounding outwards. The fraction interpolates two forecasts. It is distinct from the probability of copying a token. This post-hoc sample bound gives no confidence level, selected blend or guarantee on new data.
