# What should the neural half of a count mixture learn?

Suppose you know the true next-token distribution at a particular prefix. Should the neural predictor reproduce it? If the deployed system always averages the neural prediction with a fixed count prediction, **the best neural component generally compensates for the count model's errors**. Optimizing that system can make the neural component less accurate on its own, even with unlimited data and a perfect optimizer.

## The answer in two tokens

The true next token is a fair coin. A fixed count predictor gives the first outcome probability 0.75. To make their average fair, the neural predictor must lean equally far the other way.

| Neural component | Deployed half mixture | Mixture loss | Neural loss |
|---|---|---:|---:|
| (0.50, 0.50) | (0.625, 0.375) | 0.725416 | 0.693147 |
| (0.25, 0.75) | (0.500, 0.500) | 0.693147 | 0.836988 |

Losses are population averages in nats per target. Lean verifies the optimizer, exact fit, finiteness and both strict inequalities in `example_finite`. The decimals are rounded evaluations. Neither system has to predict zero for this tradeoff to occur.

## The finite-vocabulary theorem

Fix a finite vocabulary and two probability distributions $q$ (truth) and $c$ (counts). Allow the neural output $p$ to vary over the **closed probability simplex** at this prefix. The deployed distribution is $m=(p+c)/2$. Define the target loss by

$$
H(q,m)=-\sum_{i:q_i>0}q_i\log m_i.
$$

If $m_i=0$ on any positive-probability target, take the loss to be $+\infty$. Zero-probability targets contribute zero. The proof uses `WithTop ℝ` to enforce this convention explicitly because Lean's real logarithm is defined even at zero.

There is a **unique** normalizer $\lambda\in[1,2]$ for which the following neural probabilities sum to one. They give the unique minimizer of mixture loss.

$$
p_i^*=\max(\lambda q_i-c_i,0),\qquad
m_i^*=\max\left(\frac{\lambda q_i}{2},\frac{c_i}{2}\right).
$$

The fixed count model puts a floor of $c_i/2$ beneath each deployed probability. The remaining probability mass is allocated in proportion to the truth wherever that floor does not bind.

### Why the normalizer exists

The sum $S(t)=\sum_i\max(tq_i-c_i,0)$ is continuous. At $t=1$ each summand is at most $q_i$, so $S(1)\le1$. At $t=2$, clipping negative entries can only raise the original sum $2\sum_iq_i-\sum_ic_i=1$. The intermediate value theorem gives a solution. At any solution at least one coordinate is positive. Increasing $t$ strictly increases that coordinate and never decreases another. This gives uniqueness.

### Why no other neural prediction wins

Take any competing neural distribution $z$ whose mixture covers every target with $q_i>0$. The candidate covers all of them, since $p_i^*+c_i\ge\lambda q_i$. The inequality $\log u\le u-1$ gives, for each such target,

$$
\lambda q_i \log\frac{z_i+c_i}{p_i^*+c_i}
\le \frac{\lambda q_i}{p_i^*+c_i}(z_i-p_i^*)
\le z_i-p_i^*.
$$

The second inequality needs care when a change is negative. If $p_i^*>0$ the multiplier equals one. If $p_i^*=0$ the change is nonnegative and the multiplier is at most one. The first inequality is strict whenever $z_i\ne p_i^*$. On a zero-probability target, $p_i^*=0$ and the comparison is simply $0\le z_i$, without taking any logarithmic ratio.

Summing gives a right-hand side of zero because both distributions sum to one. The left-hand side is $\lambda[H(q,m^*)-H(q,(z+c)/2)]$. Any distinct competitor therefore has strictly larger loss. Competitors missing a required target have infinite loss.

## Three consequences for learning

1. **The deployed mixture can reproduce the truth exactly if and only if $c_i\le2q_i$ everywhere.** In this case $\lambda=2$ and $p^*=2q-c$. A count floor above truth on even one token prevents exact fit.
2. **The standalone neural optimum stays optimal for the mixture if and only if the count model is proportional to truth on its support.** Precisely, $c_i=kq_i$ whenever $q_i>0$ for one shared $k\in[0,1]$. Counts may put the remaining mass elsewhere. If every token has positive true probability, this reduces to $c=q$. For full-support $q\ne c$, replacing $p=q$ with $p^*$ strictly improves mixture loss and strictly worsens standalone neural loss.
3. **The neural loss at the mixture optimum is infinite exactly when some $q_i>0$ satisfies $c_i\ge\lambda q_i$.** For example, $q=(0.1,0.9)$ and $c=(0.6,0.4)$ give $\lambda=14/9$, $p^*=(0,1)$ and $m^*=(0.3,0.7)$. The mixture is finite even though the neural model alone misses a true outcome.

## From the theorem to the experiment

The [gradient calculation](../proof/README.md) explains how the weight $p_i/(p_i+c_i)$ changes one update. This theorem identifies the destination favored by the idealized objective. Together they separate a potential optimization problem from a change in which prediction is optimal.

Real neural models share parameters across prefixes. A finite-logit softmax cannot attain a boundary point with exact zeros. The theorem does not assert convergence, a realized empirical tradeoff, a transferable gain or a claim about rank. It assumes the count distribution stays fixed and the probabilities in the objective are the ones deployed. Separately recalibrating components can change that comparison.

## Verification

[Population.lean](Population.lean) contains the formal statements. The main entry points are `exists_level`, `unique_level`, `strict_optimum`, `unique_optimum`, `exact_fit_iff`, `proper`, `strict_tradeoff`, `unchanged_iff`, `infinite_iff` and `example_finite`. The proof of `proper` checks the strict optimality of truth for standalone log loss independently.

Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) lists 21 theorems checked with warnings treated as errors. Only the standard axioms `propext`, `Classical.choice` and `Quot.sound` appear.
