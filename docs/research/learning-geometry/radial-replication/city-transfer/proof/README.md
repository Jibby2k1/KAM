# Why changing confidence can help or hurt at fixed rank

Consider a four-token vocabulary. In both rows the target is the second token and gets probability 0.30. Its log loss and rank are identical.

| Probabilities in order | Mass after the target | Loss from that mass | Loss from unequal probabilities in the first two |
|---|---:|---:|---:|
| 0.40, **0.30**, 0.20, 0.10 | 0.30 | 0.3567 | 0.1542 |
| 0.50, **0.30**, 0.10, 0.10 | 0.20 | 0.2231 | 0.2877 |

In both rows, the last two columns sum to 0.5108 nats before rounding. Add the rank floor of log 2 to recover the loss of 1.2040 nats. A model can spend less probability on lower-ranked tokens and give the entire saving to a stronger competitor.

## The split at one prediction

Take a finite probability distribution, a target with probability $p>0$, and the set $A$ of the first $r$ tokens through the target. Include earlier ties using the same tie rule as evaluation. Write $H$ for the mass of $A$, $T=1-H$ for the mass beyond it and $E=\sum_{i\in A}(p_i-p)$ for the excess of the leading probabilities above the target. Since $H=rp+E$, we get

$$
-\log p - \log r
= -\log(1-T) + \log\!\left(1+\frac{E}{rp}\right).
$$

Both terms are nonnegative. The first is the cost of spreading probability outside the leading set. The second is the additional cost the target pays within that set compared with a uniform allocation. At rank one only the first can be positive. At the last rank only the second can be positive. Average the terms over positions after computing the split at each one. Rank and target loss alone do not identify the two contributions, as the example illustrates.

## Sharpening has two opposing effects

Raise the positive inverse temperature of a fixed logit vector. The order stays fixed. For an earlier token $i$ and later token $j$, the odds $p_i/p_j$ can only increase. Summing the cross-multiplied inequalities over $i\in A$ and $j\notin A$ shows that $H$ can only rise. Thus the first cost can only fall. Summing instead over $i\in A$ with the target as the denominator shows that $H/p$ can only rise. Thus the second cost can only rise.

This explains why a rank-preserving change in confidence can move loss in either direction. The identity itself establishes no ranking of models or empirical attribution to either component.

## Formal scope

[Slack.lean](Slack.lean) proves the mass partition, exact slack formula, nonnegativity and the two monotonicity statements under pairwise odds conditions. `exp_tilt` proves the required pairwise inequality for exponential scores with ordered multipliers and arbitrary log normalizers. The leading set is an input. The caller supplies its membership and probability inequalities, including tie treatment. The argument uses exact real arithmetic. It does not audit floating-point evaluation or the numerical examples.

In a Lean 4.23.0 project with matching Mathlib, run `lake env lean -DwarningAsError=true Slack.lean`. The [axiom audit](audit.log) lists only propext, Classical.choice and Quot.sound for all eleven results.
