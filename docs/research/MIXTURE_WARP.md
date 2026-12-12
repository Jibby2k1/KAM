# Two gates can start at the same forecast and learn on different scales

Fix one prefix. The event is “the next word belongs to the remembered set.” Its native probability is $0<b<1$. Let the initial copy share be $0<a_0<1$. The initial event probability is $s=b+(1-b)a_0$. The free gate adjusts event log odds directly. The lower gate adjusts copy log odds, keeping the event probability above $b$.

The distinction matters even when neither forecast hits that floor. With the same small residual, the lower gate changes event log odds by only a fraction $w=a_0/s$ as much. The scalar Fisher information at initialization changes by a factor of $w^2$. This is a change of coordinates for the same event forecast. It gives no automatic ranking of predictive quality.

![At one shared residual, the free and lower predictions separate. When their predictions are matched by adjusting the free residual, the lower gate has a quarter of the free gate’s scalar Fisher information at initialization.](mixture-warp.png)

## Where the attenuation comes from

Let $\sigma$ be the sigmoid. A residual $d$ added to the respective logits gives
$$
f(d)=\sigma(\operatorname{logit}s+d),\qquad
g(d)=\sigma(\operatorname{logit}a_0+d),\qquad
m(d)=b+(1-b)g(d).
$$
The lower gate's event odds are $(b+g/(1-g))/(1-b)$. Multiplying the copy odds by $e^d$ therefore multiplies the event odds by
$$
\frac{b(1-a_0)+a_0 e^d}{b(1-a_0)+a_0}=1-w+w e^d.
$$
Hence, exactly,
$$
\operatorname{logit}f(d)=\operatorname{logit}s+d,\qquad
m(d)=f(\phi_w(d)),\qquad \phi_w(d)=\log(1-w+w e^d).
$$
In this model $w$ is the initial probability that the copy component supplied a remembered word, conditional on seeing a remembered word. At residual $d$ this posterior becomes
$$
\phi_w'(d)=\frac{we^d}{1-w+we^d}=\frac{g(d)}{m(d)}\in(0,1).
$$
The slope grows with $d$ because $\phi_w''=\phi_w'(1-\phi_w')\in(0,1/4]$. For any $d>0$,
$$
0<-\phi_w(-d)<wd<\phi_w(d)<d.
$$
A downward correction is damped more strongly than the equal upward correction. The exact discrepancy from linearizing the link at any $x$ is a Bernoulli KL divergence,
$$
\phi_w(y)-\phi_w(x)-\phi_w'(x)(y-x)
=D\!\left(\operatorname{Ber}(\phi_w'(x))\,\Vert\,\operatorname{Ber}(\phi_w'(y))\right).
$$
This divergence compares posterior copy probabilities given the event. The prediction loss of the entire vocabulary is a different quantity.

## What Fisher information compares

For a forecast $p=\sigma(\eta(d))$, the log-probability derivatives are $(1-p)\eta'(d)$ on a hit and $-p\eta'(d)$ on a miss. Averaging their squares with probabilities $p$ and $1-p$ gives $F(d)=p(1-p)\eta'(d)^2$. In particular,
$$
\frac{F_{\rm lower}(d)}{F_{\rm free}(\phi_w(d))}=\phi_w'(d)^2,\qquad
\frac{F_{\rm lower}(0)}{F_{\rm free}(0)}=w^2.
$$
The first ratio compares equal event predictions. Evaluating both at the same nonzero $d$ generally compares different predictions. At initialization $F_{\rm free}=s(1-s)$ and $F_{\rm lower}=a_0^2(1-s)/s$. A separate comparison with the lower gate's own complete-data information gives $F_{\rm lower}/[a_0(1-a_0)]=w(1-b)$. These denominators answer different questions.

In the [matched implementation](gate_example/matched_gate.py), free and lower use the same fixed word conditionals on the remembered set and its complement. In either group the conditional term contributes zero derivative to the log probability. Thus the event calculation carries through to the word law on eligible rows. The Lean proof treats the binary event. It neither checks the implementation nor identifies latent component assignments in natural text.

## Worked example

Take $b=0.60$, $a_0=0.375$. Both gates start at $s=0.75$, with $w=0.5$. Scalar Fisher is $0.1875$ for free and $0.046875$ for lower.

| Residual | Free event probability | Lower event probability | Lower change in event log odds |
|---|---:|---:|---:|
| $-\log 3$ | 50.00% | 66.67% | $\log(2/3)$ |
| $0$ | 75.00% | 75.00% | $0$ |
| $+\log 3$ | 90.00% | 85.71% | $\log 2$ |

The lower residual $+\log 3$ and the free residual $+\log 2$ give exactly the same 85.71% prediction. The resulting information ratio is $(3/4)^2$, above its starting value of $1/4$.

## What could a matched correction reproduce?

For a desired free shift $u$, exactly one finite lower residual exists if and only if
$$
u>\log(1-w)=\operatorname{logit}b-\operatorname{logit}s.
$$
On this region the residual is $d=\log((e^u-(1-w))/w)$. At the boundary, the corresponding free probability equals $b$. The lower gate only approaches it in the limit. If a deployed residual is bounded by $|d|\le R$, exact reach shrinks further to $\phi_w(-R)\le u\le\phi_w(R)$. For the current clipped readout, $R$ is eight times the selected deployment strength. This is a per-prefix range allowing any residual in that interval.

There is a second restriction. Hold $a_0,b$ fixed and take three equally spaced feature vectors in an affine region. Suppose the lower residuals at the endpoints differ. Even if a free affine residual matches both endpoint predictions, strict convexity forces it to miss the middle one. The two parameterizations place different restrictions on how neighboring contexts can share corrections. This statement requires a common anchor and affine residual segments. The clipping thresholds and varying native event probabilities in real data can break those assumptions.

The unequal sensitivities apply even with the same coefficients and penalty. The [three-seed comparison](MATCHED_GATES.md) measures the resulting performance. Neither the clipping obstruction nor this local information ratio can determine which model predicts better.

## Verification

[Lean source](MixtureWarp.lean) · [Compiler and axiom audit](MixtureWarp.audit) · [Figure generator](warp_plot.py)

Lean and Mathlib 4.23.0 verified 45 statements with standard axiom dependencies. The dependencies include the [scalar mixture calculation](MixtureCurvature.lean). Build that file first.

~~~sh
lake env lean -DwarningAsError=true -o MixtureCurvature.olean MixtureCurvature.lean
lake env sh -c 'LEAN_PATH=".:$LEAN_PATH" lean -DwarningAsError=true MixtureWarp.lean'
~~~
