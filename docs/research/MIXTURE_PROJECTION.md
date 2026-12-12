# The closest copy mixture predicted better than the reader it imitated

[Interactive geometry](https://www.raulv.dev/KAM/mixture.html) · [Exploratory protocol](MIXTURE_PROJECTION_PROTOCOL.md) · [Measurements](MIXTURE_PROJECTION_RESULTS.json) · [Proof](MixtureKL.lean) · [Axiom audit](MixtureKL.audit)

**We constrained the frozen reader to make only predictions a copy gate could express. Its next-token score improved on both opened publishers in all three seeds.** The change helped when the answer was in memory and hurt when the answer was outside it. The first effect was larger. The improvement was modest, about 0.18% lower perplexity on APNIC and 0.22% on DataCite.

![The reader necessarily wins if its own distribution generates the next word. In the actual web, APNIC and DataCite records the closest mixture earns a higher score. Gains on remembered words compensate for worse misses.](../demo/imitation.png)

The gate has access to the original reader’s entire output. This comparison tests the value of constraining that output. It leaves the comparison with a separately trained gate open.

## Why the total was only part of the story

A fixed decoder already contributes probability to each remembered word. An additive copy mechanism cannot subtract that contribution. [Imposing a minimum on the total probability of memory](MIXTURE_BOUNDARY.md) barely changed the score. It still allowed individual words to violate their minima. We now impose every word constraint simultaneously, allowing the gate to change how much probability it gives to memory.

For example, the decoder gives three words probabilities of 30%, 20% and 50%. Memory contains the first two. The reader changes them to 58.5%, 6.5% and 35%. The nearest prediction a gate can express is approximately 58.5%, 11.86% and 29.64%. It has to give probability back to the second word. It takes it from the third.

![Probability allocations on three words, with the reader’s advantage plotted as the data distribution changes. Either forecast can win.](projection-example.png)

If the reader’s proposed distribution were the truth, it would save 19.07 millinats per token. If the closest gate were correct, the reader would lose 22.03. This constructed example separates a difference in representation from the effect on real predictions.

## One projection minimizes two distances

Take strictly positive native probabilities $p$ and reader probabilities $q$ on a finite vocabulary. The remembered set $S$ is nonempty and proper. Allow any gate and copy distribution on that set. Every admissible mixture has the form $w=xp+(1-x)r$ where $0\le x\le 1$ and $r(S)=1$.

There is a unique retained fraction $0<z\le1$ for which the following prediction sums to one.

$$
v_i=\begin{cases}
\max(zp_i,q_i)&i\in S,\\
zp_i&i\notin S.
\end{cases}
$$

The total is continuous and strictly increasing in $z$. It starts below one and reaches at least one. For $z<1$, $(v-zp)/(1-z)$ is a valid copy distribution. At $z=1$, the native forecast itself works.

**Total variation.** With a smaller retained fraction, outside words have at least as much missing probability as in $v$. With a larger one, the decoder supplies at least as much excess probability as in $v$. Shortfall and excess each equal total variation for normalized distributions. Thus $v$ attains the minimum.

**Forward KL.** For a competing mixture with $x>0$, subtract the three divergences and center the log ratio by $\log(z/x)$. Because $\sum_i(q_i-v_i)=0$, this changes no total. All outside coordinates cancel. Inside memory only words where the decoder contribution exceeds the reader’s assignment remain.

$$
D(q\Vert w)-D(q\Vert v)-D(v\Vert w)
=\sum_{i\in S:\ q_i<zp_i}(zp_i-q_i)\log\frac{w_i}{xp_i}\ge0.
$$

Every logarithm on the right is nonnegative. Consequently $v$ is the unique minimizing **forecast** for $D(q\Vert w)$. The stronger three-term inequality is tight whenever no extra copy probability goes to a strictly raised word, which also permits some $w\ne v$. A pure copier has infinite forward KL under these assumptions, because the reader assigns positive probability outside memory.

The [25 checked statements](MixtureKL.audit) include existence, uniqueness of the normalizing fraction, feasibility, both optimality results and the equality conditions. The proof also gives a second check. The ratio $q_i/v_i$ averages to one under $p$ and to at most one under any admissible copy mixture. These results concern exact probability laws. They give no automatic sign for observed test loss.

## The observed comparison

We reused previously examined text and replayed three frozen fits. We did not open the San Francisco Fed or SRON panels for this analysis. The primary column reports the free reader’s log-loss gain over its projection in millinats per total target. Negative values favor the projection.

| Panel | Targets per seed | Earlier combined perplexity | Free reader | Projection | Free reader gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web, 64 hosts | 53,999 | 26.05889 | 25.49010 | **25.43809** | −2.042 [−2.583, −1.532] |
| APNIC, 44 dates | 68,510 | 27.47247 | 26.82683 | **26.77886** | −1.789 [−2.221, −1.372] |
| DataCite, 31 dates | 36,896 | 26.64187 | 25.73981 | **25.68444** | −2.154 [−2.762, −1.588] |

A material advantage for the free reader required at least one millinat in each seed and a positive lower paired endpoint on both publishers. **It failed.** The projection cleared those criteria against the earlier combined reader, gaining 25.572 [21.247, 30.119] on APNIC and 36.599 [28.553, 46.922] on DataCite. All intervals use 4,000 paired host or date draws conditional on the three fits. Favoring the projection over the free reader is a descriptive observation in the opposite direction from the proposed benefit of flexibility.

| Panel | Hits | Misses | Membership | Conditional word choice | KL cost under reader |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web | −8.063 | +6.020 | −0.103 | −1.940 | +1.161 |
| APNIC | −8.438 | +6.649 | −0.348 | −1.441 | +1.250 |
| DataCite | −7.810 | +5.657 | −1.290 | −0.863 | +1.220 |

Hits plus misses give the observed gain. Membership plus conditional choice give the same gain in different coordinates. Each column uses the total number of targets. The final column answers another question. It measures how costly the restriction would be **if the free reader generated the words**.

The projection moved probability by more than $10^{-6}$ in total variation at 72.99% of APNIC and 70.24% of DataCite positions, pooling seed–target pairs. Yet the mean TV distances were just 0.00680 and 0.00635. Frequent differences in a model’s forecasts can be small and point the wrong way. On these data, protecting the decoder’s individual word contributions improved the final balance.

## Reproduction and limits

The GPU computation used 52 bisections in double precision and summed outside mass directly. Forecasts were constructed before looking up the target. All previous seed and group likelihoods reproduced within $3.0\times10^{-16}$ nats per token over 3,336 stored totals. We checked that the first batch of each panel stayed fixed under both a repeated projection and a change of label placeholder.

The [portable implementation](odds_example/projection_core.py), [paired reduction](odds_example/projection_reduce.py) and [aggregate checks](projection_plot.py) use the same definitions. Run the following with NumPy, SciPy, Matplotlib and PyTorch. The CPU examples compare bisection with sorting on 1,024 cases and check the optimum against independent convex optimization on another 128. The complete forward passes require the private model and source records.

~~~sh
python3 check_projection.py
python3 odds_example/test_projection.py
python3 projection_plot.py
~~~

For the proof, use Lean and Mathlib 4.23.0. Build the [geometric dependency](MixtureGeometry.lean) first.

~~~sh
lake env lean -DwarningAsError=true -o MixtureGeometry.olean MixtureGeometry.lean
lake env sh -c 'LEAN_PATH=".:$LEAN_PATH" lean -DwarningAsError=true MixtureKL.lean'
~~~

The improvement concerns this reader’s output on these opened sources. It cannot establish independent transfer, a gain in standalone pretraining, or superiority over learned dot attention. The [independent publisher result](MEMBERSHIP_CONFIRM.md) remains a different comparison using the original free reader.
