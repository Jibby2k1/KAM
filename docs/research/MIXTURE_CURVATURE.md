# What does a memory gate learn from a token?

Consider a fixed native predictor and a fixed copy predictor. A conventional gate can have two different learning problems. The gate may already be saturated, so its probability barely moves. Or the two predictors may agree, so the observed outcome reveals little about which source generated it. The Fisher information separates these effects exactly.

![A token can produce negative curvature. In a binary example, increasing the gap between predictors from 0.1 to 0.8 reduces the local EM slope from 99% to 36%.](mixture-curvature.png)

## One token

Let $a=\sigma(t)$ be the probability of copying. For the observed token, write $p>0$ for its native likelihood and $c\ge0$ for its copy likelihood. The token probability is $m=(1-a)p+ac$. After seeing the token, the copy probability becomes $r=ac/m$. This is the posterior under the mixture. It says nothing by itself about the token’s actual origin.

Write $B(x)=x(1-x)$. Since
$$
L(t)=-\log m=\log(1+e^t)-\log(p+ce^t),
$$
differentiating gives
$$
s=L'(t)=a-r=B(a)\frac{p-c}{m},\qquad
L''(t)=B(a)-B(r)=s^2+(1-2a)s.
$$
If the copy predictor gives the token higher likelihood than native, gradient descent increases the copy logit. If the copy predictor cannot produce that token, the score is $a$ and the update discourages copying. Equal likelihoods give zero signal. For a fixed positive likelihood ratio, saturating the gate suppresses the gradient.

**Curvature can be negative.** The sharp range is $-1/4<L''\le1/4$. At $c=0,t=0$ the upper bound is attained. Take $p=1,c=\varepsilon,t=-\log\varepsilon$ with $0<\varepsilon\le1$. Then $r=1/2$ and $L''<-1/4+\varepsilon$. In the left plot $p=1,c=1/4,t=\log4$ gives $L''=-0.09$. The Lean proof also verifies a direct violation of convexity at the midpoint of $\log2$ and $\log8$.

## Why a single shared gate is still tractable

Hold the two predictors fixed across observations. Allow the likelihoods $p_i,c_i$ to vary by observation, with fixed nonnegative weights $w_i$. Use one scalar logit $t$ for all observations. Let $J(t)=\sum_i w_i L_i(t)$. The supporting line for negative log likelihood in the **probability** coordinate implies
$$
J(u)-J(t)\ \ge\ \frac{\sigma(u)-\sigma(t)}{B(a)}J'(t).
$$
This follows by applying $\log v\le v-1$ to each ratio $m_i(u)/m_i(t)$. The inequality is strict for $u\ne t$ whenever one positive-weight observation has $p_i\ne c_i$. Consequently, any finite stationary point is globally optimal, and under that condition it is unique. An optimum can lie at a boundary with no finite stationary point.

At stationarity the observed curvature equals the empirical squared score, $J''(t)=\sum_i w_i s_i^2$. Away from stationarity their difference is $(1-2a)J'(t)$. The common factor depends on sharing the same gate. A network emitting separate logits across contexts can have a zero parameter gradient even when the curvature correction survives.

## How much information survives?

Now consider one context with finite normalized native and copy laws $P,C$, every $P_i>0$, and $C_i\ge0$. Let $m_i=(1-a)P_i+aC_i$. Average outcomes under this model distribution, keeping those weights fixed while differentiating the loss. Define the overlap and model Fisher information by
$$
\Omega=\sum_i\frac{P_iC_i}{m_i},\qquad
I=\sum_i m_i s_i^2
=B(a)^2\sum_i\frac{(P_i-C_i)^2}{m_i}
=B(a)(1-\Omega).
$$
Observing which source was chosen would give information $B(a)$ about the logit. Observing only the token retains fraction $1-\Omega$. For $P\ne C$ the fraction lies strictly between zero and one under the stated support assumptions. For $P=C$ it vanishes. The empirical mean of squared scores under an arbitrary corpus differs in general from this model expectation.

There is a learning interpretation. An expectation-maximization (EM) step replaces the gate probability by average posterior responsibility. For normalized weights define
$$
T(u)=\operatorname{logit}\left(\sum_i w_i r_i(u)\right).
$$
At an informative finite stationary point $t$ the update fixes $t$ and its derivative is
$$
T'(t)=\frac{\sum_i w_i B(r_i(t))}{B(a)}
=1-\frac{\sum_i w_i s_i^2}{B(a)}\in(0,1).
$$
For model weights $w_i=m_i(t)$ this derivative is exactly $\Omega$. The closer the derivative is to one, the more of a small logit error survives a step. These are local derivatives, with the weights held fixed. The proof establishes neither a global convergence rate nor a rate for Adam.

In the right plot $a=1/2$ and the predictors assign probabilities $(1+d)/2$ and $(1-d)/2$ to the first of two outcomes. The information fraction is $d^2$ and the EM slope is $1-d^2$. A gap of $0.1$ leaves only 1% of the source information. A gap of $0.8$ leaves 64%. These numbers are analytic illustrations.

## How to use this in KAM

For a frozen pair of predictors, track $B(a)$ and $1-\Omega$ separately by training checkpoint. A near-zero first term identifies an extreme gate probability. A near-zero second term identifies overlapping predictions. Also track the realized score $a-r$ by evidence availability. A large information fraction establishes distinguishability. A held-out log-loss comparison is still needed to determine whether copying helps. The scalar proof leaves the geometry of simultaneously learned predictors and features open.

[Lean source](MixtureCurvature.lean) · [Compiler and axiom audit](MixtureCurvature.audit) · [Plot source](curvature_plot.py)

The connection between missing information and EM is established theory. See [Meng and Rubin on convergence rates](https://doi.org/10.1016/0024-3795(94)90363-8). Here the overlap is explicit for two fixed predictors, and the [measured gate diagnostics](MATCHED_GATES.md) evaluate it on full token distributions. The [interactive example](https://www.raulv.dev/KAM/overlap.html) and [captioned film](https://www.raulv.dev/KAM/media/component-overlap.mp4) walk through the same calculation.

Lean and Mathlib 4.23.0 verified 49 statements. Among them are the per-token curvature bound, global optimality at a finite stationary shared logit, Fisher identity and local EM slope. All printed axiom dependencies are standard. Run the following inside a Mathlib environment.

~~~sh
lake env lean -DwarningAsError=true MixtureCurvature.lean
~~~
