# Every article improved. What could still erase the gain?

[Independent comparison](MEMBERSHIP_CONFIRM.md) · [Anonymous paired gains](ARTICLE_CELLS.json) · [Stress test](FINITE_SHIFT_RESULTS.json) · [Lean proof](FiniteShift.lean) · [Axiom audit](FiniteShift.audit)

**On all 63 letters, the reader made better predictions on average. On those same 63 letters, it made worse predictions on words missing from memory.** Both statements hold after averaging the three fits within each letter against the earlier combined reader. The overall improvement also holds separately in every fit. One fit improves the miss score on one letter.

This is a post hoc analysis of the fixed predictions from the San Francisco Fed evaluation. It asks how much the mix of those same observations would have to change to erase the gain. We never change a model weight or choose a different reader.

![Each letter has positive total gains while losses on misses vary. Reweighting entire letters cannot cause a tie. Reweighting by membership or jointly by letter and membership can.](../demo/finite-shift.png)

## Three ways to change the mix

1. **Change the share of each letter.** Keep the observed mix of tokens within each letter. Even putting all the weight on the least favorable letter leaves a gain of 4.476 millinats per token against the combined reader, averaged across seeds. Any mixture is a weighted average of 63 positive numbers.
2. **Change only the overall hit rate.** Keep the observed loss differences within hits and misses. A hit saves 92.413 millinats on average. A miss costs 84.427. For a hit fraction $u$, the gain is $92.413u-84.427(1-u)$. Starting from 72.38% hits, we tie at **47.74%**.
3. **Change the weight of hits and misses separately for each letter.** This produces 126 cells. A shift can now put more weight on the particular misses that cost the most. The closest tie in relative entropy occurs at **50.49%** hits. That percentage describes one specific mixture. Many other mixtures with that hit rate give different results.

A positive average across articles can coexist with a systematic loss on misses. Each letter contains enough gains elsewhere to pay for those mistakes.

## The least change required for a tie

Let $p_i>0$ be the observed fraction of tokens in a cell and $g_i$ the average reduction in log loss there, in nats per token. Each cell keeps its internal mix. We want the least relative entropy from the observed mix needed to make the gain nonpositive.

$$
\rho_*=\min_{r:\,\mathbb E_r g\le 0}D(r\Vert p),\qquad
D(r\Vert p)=\sum_i r_i\log(r_i/p_i).
$$

For a positive original mean and at least one negative cell, introduce a one-parameter family of distributions

$$
q_t(i)=p_i\exp(-t g_i)/Z(t),\qquad Z(t)=\sum_i p_i\exp(-t g_i).
$$

The numerator of the mean under $q_t$ is $\sum_i p_i g_i\exp(-t g_i)$. It starts positive, decreases strictly and eventually becomes negative. There is exactly one positive $t_*$ with zero mean. Expand the logarithm to obtain

$$
D(r\Vert p)=D(r\Vert q_t)-t\,\mathbb E_r g-\log Z(t).
$$

For $t=t_*$ and any distribution that erases the gain, the first two terms on the right are nonnegative. Only $r=q_{t_*}$ attains equality. Thus **the closest tie has cost $-\log Z(t_*)$**. The same identity gives the curves in the figure. At radius $D(q_t\Vert p)$ no distribution inside that KL ball achieves a smaller mean gain than $q_t$, for $t>0$.

| Comparator | Lowest gain over mixtures of whole letters, millinats | KL to tie by hit rate only | KL to tie by letter and hit status | Hit rate at closest joint tie |
| --- | ---: | ---: | ---: | ---: |
| Earlier combined reader | +4.476 | 0.134541 | 0.120075 | 50.49% |
| Equal-size calibration spline | +6.046 | 0.624167 | 0.338437 | 43.16% |

The comparison with the equal-size spline has a smaller average gain yet tolerates a larger shift by this measure. Its losses on misses are smaller, averaging 12.673 millinats per miss. A ranking by average performance alone misses that distinction. These two KL scales depend on the cells, controls and observed token mix. Reweighting by outcome is an artificial stress test. It does not simulate a particular deployment shift or establish robustness on unseen text.

## Reproduce the calculation

Run these commands from this directory with Python, NumPy and Matplotlib.

~~~sh
python3 finite_shift.py
python3 check_shift.py
python3 shift_plot.py
~~~

The [calculation](finite_shift.py) uses anonymous counts and paired loss differences summed separately for hits and misses. Seeds are averaged with equal weight within each cell. Every total is checked against the independent result. The [second implementation](check_shift.py) uses 58-digit decimal arithmetic, a dual lower bound and a feasible upper bound. All 16 numerical thresholds agree to six decimal places, covering two partitions, two comparisons and the three individual seeds plus their mean. The [figure](shift_plot.py) uses the same cell records.

Lean verifies the finite-distribution results under exact arithmetic. The decimal check is numerical. The anonymous table omits source prose, identifiers, parameters and individual token scores. These are the same 63 dates, with no additional observations or independent statistical test.
