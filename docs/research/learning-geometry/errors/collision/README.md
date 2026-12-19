# A balanced error histogram can hide a predictable interaction

Let $A,B$ be independent fair signs and $Y$ a binary answer. With $|\delta|<1/2$ set

$$
\Pr(Y=1\mid A,B)=\tfrac12+\delta AB.
$$

The fixed reader predicts one half. Its residual $e=Y-1/2$ takes each of $-1/2,+1/2$ with equal probability, whatever the signal strength. In fact $\mathbb E f(e)=[f(-1/2)+f(1/2)]/2$ for every real function $f$. No statistic of this marginal law alone can distinguish the different signal strengths.

## What the joint law reveals

The conditional mean residual is $\delta AB$. Averaging over the four sign pairs gives

$$
\mathbb E e=\mathbb E[eA]=\mathbb E[eB]=0,\qquad
\mathbb E[eAB]=\delta .
$$

Four joint cells have probability $1/8+\delta/4$ and four have $1/8-\delta/4$. The product of the input and answer marginals gives each cell $1/8$. A collision means two independent draws land in the same cell. Its probability is the sum of squared cell masses.

$$
C(P)=\frac{1+4\delta^2}{8},\quad C(P_{AB}P_Y)=\frac18,\quad
C(P)-C(P_{AB}P_Y)=\sum_{a,b,y}(P(a,b,y)-P_{AB}(a,b)P_Y(y))^2=\frac{\delta^2}{2}.
$$

This last equality uses the uniform product law here. The collision difference detects dependence but loses the sign. The product moment retains it. For example, at $\delta=\pm0.3$ the joint collision probability is 0.17 in both cases, against 0.125 under independence. The preferred prediction rule reverses.

[Lean source](Collision.lean) enumerates all eight outcomes in exact real arithmetic. The probability interpretation requires the stated range of δ. This is a finite construction about one fixed forecast. It makes no claims about learning the product, information estimates on real data or the benefit of a particular loss.

Run **bash proof.sh** with Lean 4.23.0 and built Mathlib v4.23.0 and its dependencies on LEAN_PATH. The [script](proof.sh) checks every theorem name against the [axiom audit](audit.log), treating warnings as errors.
