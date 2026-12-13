# What a count correction protects

Consider one causal attention row **before the signed gate**. Keep one group of keys exempt from a score penalty and call all other visible keys the remote group. The actual recent prior exempts the latest three positions. For the spread control, two of the exempt positions can be far away.

## Repeated keys and learned competition

Let $a>0$ be the sum of exponentiated exempt scores. With $n>0$ remote keys, let $B=\sum_i e^{s_i}$. The [implementation](../context.py) subtracts $\log n$ from each remote score. Exponentiating turns the remote sum into its average $B/n$. The exempt group therefore receives

$$
p=\frac{a}{a+B}\quad\text{under ordinary attention},\qquad
q=\frac{a}{a+B/n}\quad\text{with the correction}.
$$

Make $k>1$ identical copies of every remote score and value, counting the original among the copies. Ordinary attention strictly lowers the exempt mass because the denominator becomes $a+kB$. Corrected attention leaves it unchanged. Its output is also unchanged in every coordinate. If $A$ is the exempt weighted numerator for that coordinate, the output is

$$
\frac{A+\frac1n\sum_i e^{s_i}v_i}{a+B/n}.
$$

Both remote averages survive uniform replication. For equal scores and three exempt keys, the corrected mass is $3/4$. With a common learned increase $t$ in the remote scores, the remote group wins more than half the mass exactly when $t>\log a-\log(B/n)$. A bias toward recent tokens therefore leaves a route for high-scoring distant evidence.

## A single distant clue still competes with every copy

A particular remote key with raw score $s$ gets more than half the entire row exactly when

$$
s > \log(na+b),
$$

where $b$ sums the exponentiated scores of all other remote keys. Ordinary attention requires only $s>\log(a+b)$. At the last query of a 150-position window, suppose the three exempt keys and 146 remote distractors all score zero. The remaining remote key must beat $\log(587)\approx6.375$ with correction and $\log(149)\approx5.004$ without it. This is a threshold for majority attention, not a requirement for answering correctly.

## Exact information cost

The relative weights **within** each group are unchanged. If $P,Q$ are the original and corrected attention distributions, the conditional probabilities cancel in each likelihood ratio. Thus

$$
D(P\Vert Q)=p\log\frac p q+(1-p)\log\frac{1-p}{1-q}.
$$

The correction raises the exempt log odds by $\log n$. Adding the reverse divergence gives the exact symmetric cost in nats

$$
D(P\Vert Q)+D(Q\Vert P)=(q-p)\log n.
$$

This compares attention laws at fixed scores. It says nothing by itself about vocabulary KL, next-token loss or which scores training will learn. The copying argument keeps the exempt group fixed and duplicates every remote score and value uniformly. Adding new tokens to a sequence can change positions, hidden states and scores. If there are no remote keys, the implementation leaves the row unchanged.

## Verification

[CountPrior.lean](CountPrior.lean) verifies the penalty, replication and dilution results, the two competition thresholds, within-group cancellation and the KL identities. The output argument applies to any scalar coordinate. The KL reduction uses arbitrary shared positive normalized conditional laws. The numerical example illustrates the formulas. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib available on the Lean path. [The audit](audit.log) lists all 17 theorems.
