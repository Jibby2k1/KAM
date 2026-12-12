# When does changing the copy gate actually help?

A proposed gate can point in a useful direction and still move too far. Two slopes distinguish a bad direction from an excessive step. Both can be computed from one set of paired forecasts.

[Lean proof](CueAlignment.lean) · [Compiler and axiom audit](CueAlignment.audit)

## Hold the predictions fixed and move only the share

For the realized target on row $i$, let $p_i$ be its native probability and $c_i$ its probability under normalized memory votes. Both can vary across rows. Within each row the two gates share these components. Let $a_i,b_i$ be their copy shares. Require both target probabilities $q_{0i}=(1-a_i)p_i+a_i c_i$ and $q_{1i}=(1-b_i)p_i+b_i c_i$ to be strictly positive. No positive floor is required on $c_i$ itself.

Move a common fraction $t\in[0,1]$ from the old shares to the new ones. Since the mixture is affine in its share, the realized probability ratio is

$$
\frac{q_{ti}}{q_{0i}}=1+t v_i,\qquad
v_i=\frac{(b_i-a_i)(c_i-p_i)}{q_{0i}}>-1.
$$

More copying helps that row exactly when memory gave the observed target more probability than the decoder did. If the target was absent from memory, $c_i=0$ and $v_i=-(b_i-a_i)/(1-a_i)$. A hit by itself does not guarantee that memory favored the target more strongly.

For fixed nonnegative weights $w_i$, set $G(t)=\sum_i w_i\log(1+t v_i)$. Choose weights summing to one for mean gain in nats. The exact full-step gain is

$$
G(1)=\underbrace{\sum_i w_i v_i}_{G'(0)}
-\underbrace{\sum_i w_i[v_i-\log(1+v_i)]}_{\text{cost of the finite step}}.
$$

The remainder in brackets is nonnegative and vanishes exactly at $v_i=0$. The total cost is zero exactly when every positive-weight row preserves its realized target probability. This need not preserve all other word probabilities.

## Two tests for the whole segment

The slope is $G'(s)=\sum_i w_i v_i/(1+s v_i)$. Applying the logarithm tangent inequality to $(1+t v_i)/(1+s v_i)$ proves $G(t)-G(s)\le(t-s)G'(s)$. When $t\ne s$, a single changed target probability of positive weight makes the inequality strict. Hence

$$
\sum_i w_i\frac{v_i}{1+v_i}=G'(1)\le G(1)\le G'(0)=\sum_i w_i v_i.
$$

Both bounds are strict in the presence of any such change. The same bounds apply to a single row with unit weight.

| Measured condition | Consequence on these rows |
| --- | --- |
| $G'(0)\le0$ | No step improves on the starting gate. Conversely, if no step improves, this condition holds. |
| $G'(1)\ge0$ | The full step maximizes gain on the segment. Conversely, a maximizing full step has this sign. A strictly positive final slope gives a unique maximum. |
| $G'(0)>0$ and $G'(1)<0$ | Both endpoints can be improved on. The full-step gain can have either sign. |

The converse signs follow from the one-sided difference quotients at an optimum. The argument uses the classical logarithm tangent inequality and elementary calculus. Its value here is the checked connection between measured gate changes and the sign of the gain.

## A switch that goes too far

Suppose 40% of the targets are A and 60% are B. A native forecast gives A probability 0.20 and a memory forecast gives it 0.80. Move from zero copying to full copying. On A, $v=3$. On B, $v=-0.75$. The mean initial slope is $+0.75$ and the final slope is $-1.50$. The full step **loses 0.27726 nats** per word. One third of the step gives A probability 0.40 and **gains 0.10465 nats** per word.

## Scope

Lean checks the affine switch, positivity along the path, exact decomposition, strict weighted bounds, analytic derivative and both endpoint criteria. The example is illustrative. The proof uses real arithmetic. In software, sum in sufficient precision, evaluate small relative changes with a stable logarithm, and check the gain against direct paired log scores. Near a zero slope, report numerical uncertainty.

These are statements about the measured rows, their fixed weights and a common fraction of the **probability-share** switch. Interpolating model weights or logits, retraining the components, or choosing separate fractions after seeing each target defines a different test. Choosing a fraction on evaluation labels makes the result exploratory. For a transfer claim choose it on separate data, freeze it and score independently with paired uncertainty at the relevant sampling unit. Neither slope estimates population mutual information.
