# Does the reader benefit from predictions a copy gate cannot make?

[Move the prediction in a triangle](https://www.raulv.dev/KAM/mixture.html) · [Protocol](MIXTURE_BOUNDARY_PROTOCOL.md) · [All measurements](MIXTURE_BOUNDARY_RESULTS.json) · [Lean proof](MixtureGeometry.lean) · [Compiler audit](MixtureGeometry.audit)

**A simple explanation failed.** A conventional gate can increase the probability of a remembered word set. Our reader can also decrease it below the decoder’s original estimate. Removing that extra freedom barely changed the average score on two previously examined publishers. Even keeping only increases over the original copier retained **93.86% of the gain on APNIC and 97.38% on DataCite**.

A second difference remains. The reader often assigns too little probability to a particular remembered word for any such gate to reproduce its prediction. The experiment measures how common this is. It leaves open whether that extra flexibility improves the score against a separately trained mixture.

![Roughly seven in ten forecasts violate the total or a word-level constraint. Blocking reductions below the decoder’s estimate changes average scores very little.](../demo/mixture-boundary.png)

Adaptive interpolation has a history. [Merity et al.](https://arxiv.org/abs/1609.07843) combine a contextual pointer and a vocabulary predictor. [He et al.](https://aclanthology.org/2021.emnlp-main.461.pdf#page=5) use model confidence and entropy among the inputs to a retrieval decision. [Jiang et al.](https://aclanthology.org/2022.emnlp-main.367/) use confidence to refine both retrieved predictions and interpolation in translation. The comparison here isolates a geometric restriction of a fixed decoder with a memory-only copy distribution. It does not evaluate those trained systems.

**[Follow-up on the same records](MIXTURE_PROJECTION.md).** Constraining the entire forecast to the nearest feasible mixture improved its average score. This projection depends on the free reader.

## From a gate to a geometric region

Let $p$ be the original decoder distribution on a finite vocabulary, $S$ the remembered set with $0<b=p(S)<1$, and $r$ any probability law supported on $S$. A conventional mixture produces

$$
v=(1-\alpha)p+\alpha r,\qquad 0\le\alpha\le 1.
$$

All such $v$ lie in the convex hull of $p$ and the simplex on $S$. The same formula allows different gates and memory forecasts for every prefix. For a proposed forecast $q$, write $n=q(S)$. Matching $v=q$ forces two things.

1. **The total must be high enough.** We have $n=b+\alpha(1-b)$, hence $n\ge b$ and $\alpha=(n-b)/(1-b)$.
2. **The original decoder still supplies every word.** With $z=1-\alpha$, every remembered word needs $q_i\ge zp_i$, and every other word needs $q_i=zp_i$. For positive $\alpha$ these conditions suffice. Set $r_i=(q_i-zp_i)/\alpha$ on the remembered set and zero elsewhere. At $\alpha=0$ the only possible forecast is $p$.

The [interactive example](https://www.raulv.dev/KAM/mixture.html) uses $p=(0.30,0.20,0.50)$ and $S=\{A,B\}$. Giving the first two words 65% forces a memory share of 30%. The decoder still supplies 14% to B, so a forecast of $(0.585,0.065,0.35)$ is impossible. Keeping the 65% total requires moving at least 7.5 percentage points of probability. If we let that total change, the minimum drops to $3/56$, about 5.36 points.

## Exactly how far away is the nearest mixture?

For a fixed retained decoder share $z$, define

$$
E(z)=\sum_i [zp_i-q_i]_+,\qquad
F(z)=\sum_{i\notin S}[q_i-zp_i]_+.
$$

The minimum total variation distance over all memory laws is **$\max\{E(z),F(z)\}$**. The decoder already supplies the excess $E(z)$. Memory cannot fill the outside shortage $F(z)$. To attain the larger bound, use the available copy mass to fill shortfalls inside $S$ in proportion to their sizes. If the copy mass exceeds the shortfalls, the surplus can go anywhere in $S$.

Allowing the gate to vary, $E$ increases weakly and $F$ decreases weakly. Their difference is

$$
E(z)-F(z)=\sum_{i\in S}[zp_i-q_i]_+ +z(1-b)-(1-n).
$$

This is strictly increasing, starts nonpositive and ends nonnegative. Continuity gives a unique crossing in $[0,1]$. Lean verifies that a crossing gives a global minimizer. The open circle in the interactive plot uses this calculation.

The [Lean module](MixtureGeometry.lean) also gives a certificate without optimizing a gate. A mixture is within total variation $d\ge 0$ of $q$ exactly when, for every set $U$ of outside words and every vocabulary subset $T$,

$$
\begin{aligned}
q(U)-p(U)&\le d,\\
p(T)q(U)-q(T)p(U)&\le d[p(T)+p(U)].
\end{aligned}
$$

Each inequality limits the same scalar $z$. A single violation rules out the entire mixture family. In a second example checked in Lean, $p=(3,1,4)/8$ and $q=(1,5,2)/8$. Matching the total on the first two words gives minimum distance $1/16$. Relaxing that constraint gives $1/28$ at $\alpha=4/7$. Taking $T$ to be the first token and $U$ the third gives $1/32\le 7d/8$, certifying that no gate can do better.

The [independent linear program](check_mixture.py) checks both fixed and freely optimized gates on 337 generated cases each. Run it with Python, NumPy and SciPy. The largest discrepancy was below $3\times10^{-16}$. Lean verifies identities in exact arithmetic. The linear program checks their numerical implementation.

## What the GPU intervention isolates

The [frozen forecast](MEMBERSHIP_CONFIRM.md) chooses $n$ independently of the conditional forecasts. Replace it by $\max(n,b)$ with no refit. For a hit on a changed row, the free reader's gain over this restriction is $\log(n/b)<0$. On a miss it is $\log((1-n)/(1-b))>0$. Unchanged rows contribute zero. The net gain across all targets is the empirical question.

A second comparison uses the original copier's mass $s$ in place of $b$. The copier can raise the native mass, so a prediction below $s$ can still be above $b$. The copier minimum has a different interpretation. Both interventions keep the same choice of words inside and outside memory. The restrictions can leave individual words outside the region that a mixture can reach.

This diagnostic was run after seeing the earlier membership results. No additional data from the San Francisco Fed or SRON entered these comparisons. All fits remained frozen across 53,999 web, 68,510 APNIC and 36,896 DataCite targets per seed. The decision rule requires an improvement of at least one millinat per total target in every seed and positive lower 95% endpoints on both publishers. Intervals resample entire hosts or dates 4,000 times with the three fits together. The web panel is descriptive.

## Results on the opened sources

Gains are millinats of log loss saved per total token by the free reader, with paired 95% intervals. The minimum applies only to the probability of the remembered set. A negative gain favors the restriction.

| Source | Below decoder | Gain over decoder minimum | Below copier | Gain over copier minimum |
| --- | ---: | ---: | ---: | ---: |
| Web diagnostic | 4.56% | +0.001 [−0.029, +0.029] | 40.72% | +1.367 [+0.802, +1.940] |
| APNIC | 5.26% | +0.005 [−0.023, +0.033] | 43.54% | +1.461 [+0.915, +1.987] |
| DataCite | 3.35% | −0.024 [−0.048, +0.0004] | 38.81% | +0.904 [−0.796, +2.105] |

Neither restriction met the two-publisher rule for a material cost. The small average effect for the decoder minimum includes offsetting changes on hits and misses. On APNIC the free prediction lost 0.2425 millinats on hits and gained 0.2473 on misses per total target. The average hides the direction of the two changes.

| Perplexity | Earlier combined reader | Free reader | Decoder minimum | Copier minimum |
| --- | ---: | ---: | ---: | ---: |
| Web diagnostic | 26.05889 | 25.49010 | 25.49013 | 25.52496 |
| APNIC | 27.47247 | 26.82683 | 26.82695 | 26.86605 |
| DataCite | 26.64187 | 25.73981 | 25.73921 | 25.76310 |

The retained shares use reductions in **log loss** against the earlier combined reader. On APNIC the copier minimum kept 22.321 of 23.782 millinats. On DataCite it kept 33.541 of 34.445. These are descriptive ratios on opened sources.

### How often is a forecast outside the mixture region?

The percentages pool seed–target pairs. The real outside conditional differs from the normalized native one by less than $5\times10^{-16}$ in total variation. For predictions meeting the decoder minimum, sum the excess of the retained decoder probabilities over the actual prediction on remembered words. We flag a sum above $10^{-6}$. A smaller difference provides no certificate of exact equality.

| Source | Word constraint violated among those meeting the total | Mean excess given that the total passes | Total too low or word constraint violated, all rows |
| --- | ---: | ---: | ---: |
| Web diagnostic | 71.89% | 0.00982 | 73.17% |
| APNIC | 71.49% | 0.01100 | 72.99% |
| DataCite | 69.21% | 0.01124 | 70.25% |

These mean discrepancies are for a gate forced to match membership, up to the outside rounding term. The unrestricted minimum over the gate can be smaller. The GPU run did not optimize that distance for every token. The structural percentages establish a difference in the predictions that the models can express. They cannot tell us whether a retrained copy gate would predict the next word better.

### Checks

The decoder and optimizer fingerprints matched at four checkpoints for three seeds. Original losses matched 4,170 archived group values within $1.6\times10^{-14}$ nats per target. Excluding gaps below $10^{-12}$ did not change any count of predictions below the native probability. The primary forecasts were computed with masked targets. The first batch on each panel used a second placeholder to check invariance. Replaying a sealed training trajectory supplied the fixed model. No new coefficient or threshold was selected on these panels.

Run the [probability checks](odds_example/test_floor.py) using PyTorch and NumPy, the [geometric check](check_mixture.py) with NumPy and SciPy and the [aggregate check](mixture_plot.py) with Matplotlib. The public examples exercise all 128 remembered sets on seven words and the same [intervention](odds_example/floor_core.py) and [paired resampling](odds_example/floor_reduce.py) calculations. Natural-text forward passes need the private model and data.

~~~sh
python3 odds_example/test_floor.py
python3 check_mixture.py
python3 mixture_plot.py
~~~

[Earlier membership experiment](MEMBERSHIP_CONFIRM.md) · [Why reversal alone can mislead](GAP_INTERVENTION.md) · [What changes when misses become more frequent](FINITE_SHIFT.md)
