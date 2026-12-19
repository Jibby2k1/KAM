# What subtracting memories removes

**Pair differences erase a correction shared by every memory.** A router that knows the next answer can choose the most favorable differences. It still cannot recover a component that all of those differences removed.

This is a statement about the possible updates of a specific rule. The following example holds the original reader fixed, gives the two methods the same total absolute donor weight and compares their actual log probabilities.

## A shared component

A donor residual $R_a$ is the observed one-hot label minus the donor's original forecast. Add the same vector $v$ to every residual. For any pair,

$$
(R_a+v)-(R_b+v)=R_a-R_b.
$$

Every weighted sum of these differences is unchanged at fixed weights. If the weights themselves depend on the residuals, the chosen point can move, but the set reachable by independently choosing the weights stays the same. The mean moves by $v$. When all residuals are identical, every difference vanishes for every choice of weights.

## Match the donor weight budget

With three donors the centered assignment averages three changes of the form $(p_{ab}-1/2)(R_a-R_b)$. Write $g_{ab}=2p_{ab}-1$, so $|g_{ab}|\le1$. Expanding the mean gives $x=\sum_a w_a R_a$ with

$$
(w_0,w_1,w_2)=\frac16(g_{01}+g_{02},\,g_{12}-g_{01},\,-g_{02}-g_{12}).
$$

These coefficients sum to zero, and each has magnitude at most $1/3$. For three numbers with zero sum, the sum of absolute values is twice the largest magnitude. Hence $\sum_a |w_a|\le2/3$, attained at $g=(1,1,1)$. The scaled mean uses $(2/9,2/9,2/9)$, also costing $2/3$. The ordinary mean costs one. This comparison matches the sum of absolute donor coefficients. The resulting logit changes need not have the same length.

[Centering.lean](Centering.lean) proves the translation identity, donor expansion, zero sum, sharp budget and scaled mean representation.

## Three distinct memories

The query starts at equal chances of A and B. Its actual answer is A. The three donor answers were also A, while their forecasts assigned A probabilities $1/2,3/5,7/10$. Their residuals have the form $(a,-a)$ with $a=1/2,2/5,3/10$.

An edit $x$ increases the score for A relative to B by the margin $M=x_A-x_B$. The new probability is $1/(1+\exp(-M))$. Increasing the margin strictly increases the gain in log probability for A.

For centered assignments the margin is $(g_{01}+2g_{02}+g_{12})/30$. Even with advance knowledge that A is correct, it can reach only $2/15$. The scaled mean keeps part of the shared direction and attains $8/15$.

| Rule | Absolute donor weight | Margin | Chance of A | Log gain in nats |
|---|---:|---:|---:|---:|
| No correction | 0 | 0 | 50.00% | 0 |
| Best centered choice for A | 2/3 | 2/15 | 53.33% | 0.0644 |
| Scaled mean | 2/3 | 8/15 | 63.03% | 0.2315 |
| Ordinary mean | 1 | 4/5 | 69.00% | 0.3220 |

The [example proof](Examples.lean) establishes the exact margins and strict log-gain inequalities. The displayed decimal values are rounded evaluations. For identical donors that each predicted A with probability one half and observed A, every centered edit leaves the forecast unchanged. The scaled and ordinary means both strictly improve it.

If the query answer were B, moving toward A would hurt. This construction shows how mean pooling can exceed a centered router's hindsight ceiling. It does not establish that the donors predict new answers, that a particular dataset has this property, or that averaging generally wins.

## Replay

Use Lean 4.23.0 with built Mathlib v4.23.0 and dependencies on LEAN_PATH. Run **bash proof.sh** here, optionally setting LEAN_BIN to the Lean executable. The [verification script](proof.sh) treats warnings as errors and checks all 24 theorem names against the [axiom log](audit.log). Only propext, Classical.choice and Quot.sound occur.
