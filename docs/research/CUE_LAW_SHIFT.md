# How can a closer forecast predict worse?

On the Web diagnostic, weighting a gate fit by Fisher information did a better job reproducing a reference model. It gave **less** probability to the words people wrote, on a geometric-mean basis. We can locate the reversal exactly by keeping both forecasts fixed and changing only how we weight the words.

[Lean proof](CueLawShift.lean) · [Compiler and axiom audit](CueLawShift.audit)

## Two ways to score the same forecasts

Fix a prefix and positive forecasts $A,B$ on a finite vocabulary. A word $i$ earns $B$ a gain of $z_i=\log(B_i/A_i)$ nats over $A$. Let $q$ be a reference distribution and $P$ the distribution used for evaluation. Adding and subtracting the reference average gives

$$
\underbrace{\mathbb E_P z}_{\text{evaluation gain}}
=\underbrace{D(q\Vert A)-D(q\Vert B)}_{\mu=\mathbb E_q z}
+\underbrace{\sum_i(P_i-q_i)z_i}_{\text{change in gain}}.
$$

Positive gain means lower log loss for $B$. A win under $q$ disappears if enough weight moves toward words that $A$ favors.

In the forward comparison, $A$ uses ordinary least squares and $B$ uses Fisher-weighted least squares. Both transfer a gate from a warm checkpoint to one 128 updates later. The reference replays the old gate correction on the later decoder and memory. The observed word $y$ supplies $P=\delta_y$, so $\mathbb E_P z=z_y$.

| Web diagnostic, 53,999 targets | Gain in millinats per target | Paired 95% interval |
|---|---:|---:|
| Reference words, weighted by $q$ | +1.337 | [+1.017, +1.690] |
| Change from reference to observations | −3.365 | [−4.339, −2.429] |
| Observed words | −2.028 | [−2.860, −1.191] |

The identity holds at every prefix before averaging over positions and three seeds. Intervals use 24,000 paired resamples of 64 hosts, keeping seeds together. This exploratory panel was already open.

Along $P_t=(1-t)q+tP$, mean gain is a straight line. With $\mu>0$ and $\nu=\mathbb E_P z<0$, it crosses zero at $t_*=\mu/(\mu-\nu)$. The same formula applies to averaged gains if every prefix uses the same $t$. Here the crossing is **39.74%** of the way from the reference to the observed labels. This is a scoring thought experiment. It estimates neither a training weight nor a fraction of corrupted labels.

## How much reweighting can erase a lead?

Suppose $q_i>0$ on the common support. Put $V=\operatorname{Var}_q(z)$. Since $\sum_i(P_i-q_i)=0$, we can replace $z_i$ with $z_i-\mu$ in the change term. Cauchy–Schwarz then gives

$$
|\mathbb E_P z-\mu|
=\left|\sum_i\frac{P_i-q_i}{\sqrt{q_i}}\sqrt{q_i}(z_i-\mu)\right|
\le \sqrt{\chi^2(P\Vert q)\,V},
\qquad
\chi^2(P\Vert q)=\sum_i\frac{(P_i-q_i)^2}{q_i}.
$$

For $\mu>0$ and $V>0$, **a tie or loss requires at least $\mu^2/V$ in Pearson divergence**. This minimum is exact whenever all entries of the following candidate are nonnegative.

$$
P_i^*=q_i\left[1-\frac{\mu}{V}(z_i-\mu)\right].
$$

The centered term sums to zero under $q$, so the weights sum to one. Their mean score is $\mu-(\mu/V)V=0$ and their divergence is $\mu^2/V$. If a weight would be negative, the lower bound still holds. With $V=0$, the score is constant on the support.

For example, take $q=(0.7,0.3)$, $A=(0.4,0.6)$ and $B=(0.6,0.4)$. The two scores are $\pm\log(1.5)$. A tie requires equal word weights. The construction gives $(0.5,0.5)$ at a cost of $4/21$.

For one observed word, $\chi^2(\delta_y\Vert q)=1/q_y-1$, which can be huge for a rare word. The bound may therefore be loose. A single label does not reveal the population law. The table reports the signed change directly and makes no claim about its cause.

Lean 4.23.0 with Mathlib v4.23.0 verifies 19 statements, including the sign threshold and the feasible minimum under unrestricted reweighting of a finite law. The arithmetic example and Web measurements are separate.

[Return to the experiment](FISHER_FORECAST.md) · [Reference and observed scores](FINITE.json) · [Change of law and sensitivity checks](SHIFT.json)
