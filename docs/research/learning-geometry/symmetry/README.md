# Who benefits when memory learns from mistakes?

[Move one feature](https://www.raulv.dev/KAM/roles.html) · [Earlier training curves](../partners/) · [Worked proof](proof/) · [Prediction bound](bound/) · [Scorecard](../../BENCHMARKS.md)

Imagine a reader that is about to guess a word. It can look at the mistakes it made on three old passages. Two offer competing corrections. The third serves as a reference to decide which correction belongs with the new passage. **A better match can help the familiar passage while leaving the new prediction unchanged or even making it worse.**

We found a mathematical reason this can be hard to detect during training. We then changed exactly which references a small projection had seen. On the five text panels, exposure helped the reference under both training objectives. The new query showed no reliable benefit. A separate upper bound quantifies how little this particular correction could buy even with perfect information.

## 1 · What does the criterion reward?

[Erdoğmuş and Príncipe](https://www1.ece.neu.edu/~erdogmus/publications/J005_MEEvsMSE.pdf) studied learning from the distribution of errors. [Sánchez Giraldo and Príncipe](https://arxiv.org/abs/1301.3551) used a matrix analogue of conditional entropy to learn a distance. We applied that second idea to the errors of a frozen language model. The [kernel construction](../partners/kernel/) keeps the same diagonal and total weight per row. It measures agreement of errors under two possible matchings. This finite score makes no claim to estimate population mutual information.

An error is a vector $u$ with one count for the observed word, minus the model's probabilities. It says which predictions to raise or lower. If the new query gets edit $d$, the reference gets the opposite edit in our diagnostic. Define their alignments by $Q=u_q^T d$ and $R=-u_r^T d$. Positive alignment means that an infinitesimal edit in that direction would help. To get the actual log probability saved, subtract the cost of moving the forecast, $D_{KL}(p_{old}\\Vert p_{new})$. Even a positive alignment can be too small to pay that cost.

During fitting, every row takes a turn as query and as reference. For every arrangement with given weight, the reversed arrangement has the same weight. Reversal negates the edit and exchanges Q and R. **The two average alignments are therefore identical functions of the model weights. Their gradients agree wherever defined.** A single global mixing weight between the two cannot change that training signal.

For our four-row score the initial derivative of the entropy saving with respect to error-kernel precision is $(Q+R)/5$. On the complete fitting bank this averages to $2\\bar Q/5$. This local relation does not equate the finite-width objective with log probability. On a new passage the roles no longer reverse. In a [four-row example](proof/Outside.lean), the new query loses exactly as much alignment as the reference gains. Entropy saving stays at zero at every width while the probability of the right answer falls from **50% to 42.36%** at feature value one. [Try it](https://www.raulv.dev/KAM/roles.html).

![Agreement of query, reference, entropy and likelihood gradients on fitting and external examples](gradient.svg)

The 384 parameters map 48 frozen features to eight coordinates. At each checkpoint we asked which small parameter change would improve a score. The cosine is one when two directions agree and zero when they are perpendicular. Query and reference alignment gradients agreed to within 4.66 × 10⁻¹⁶ in norm on the full fitting distribution. After 32 narrow-entropy updates, the cosine of the entropy-saving gradient with the query log-gain gradient averaged .991 on fitting examples, .576 on Web and .525 on technical text. Taking a step of length .001 along the normalized fitting entropy gradient helped six of six fitting starts, two Web starts and three technical starts. The perturbations are tiny. These are local observations about the same fitted projections.

[Gradient comparisons](angles.csv) · [Across panels](transfer.csv) · [Paired perturbations](probes.csv) · [Checks](checks.csv). Q and R denote alignments, L is query log gain, B and N are broad and narrow entropy savings. Technical gradients average sites before computing a cosine.

## 2 · Change which reference the projection saw

![Seeing a reference improves reference loss with unresolved changes for new queries](reference.svg)

We kept the new query, all three candidates and the scoring reference fixed across comparisons. We changed the references used during fitting. A second fit saw one of two alternative references instead, with the other rows in that group unchanged. We compared the original with the mean of those two fits. Comparing just the two alternatives is a sham. Each model made the correction using candidate errors and prefix states, with no query or scoring-reference label supplied to the correction at prediction time. A reference that appeared in training did contribute its label to training.

* We fixed the reader at 216 updates and used six starts. We selected six different bank hosts per group with the same last two tokens and position. We split the six hosts into two trios, then exchanged their roles and repeated. The 70 groups formed 12 blocks. All selected hosts in a block were disjoint and absent from that block's background examples. A host can recur in another block.
* Each fit used 128 groups of four rows, 32 full-batch Adam updates and step size .015. Each block had six configurations and one more that excluded all selected hosts and groups. The excluded fit used other groups in their place. Log likelihood and the narrow entropy score each trained 504 projections. The entropy kernel has agreement .25 at the median positive squared error distance in the common background. Scoring followed completion of all fits.
* Every change replaces one reference in each of five or six groups at once. This identifies a block intervention. It cannot identify the contribution of a single host, label or training example. The exclusions apply to the projection. The base reader remains fixed.

| Narrow entropy, millinats saved per matched position | Web | Technical |
|---|---:|---:|
| Familiar reference, log gain | +7.446 [1.165, 16.135] | +9.368 [1.500, 21.525] |
| New query, log gain | −0.676 [−3.335, 1.071] | −0.106 [−1.704, 1.401] |
| Sham, reference alignment | +0.275 | +0.396 |
| Unseen groups and hosts, query gain vs unchanged reader | −1.127 | −1.944 |
| Unseen groups and hosts, query gain vs initial projection | −1.173 | −1.378 |

Intervals here resample groups defined by suffix and position. A separate check resamples sources or dates within sites. Both use 30,000 paired draws with percentile tails .025/32, conditional on the six fits per setting. Starts are averaged first. For technical text we give each of four sites equal weight and preserve shared group draws across sites. A gain requires at least one millinat, five positive starts, both lower limits positive and a positive sign after every single source, group or assignment block deletion. The reverse rule applies to harm.

Reference alignment, its excess over query alignment and reference log gain cleared the rule under both objectives on both families. Sham magnitudes were below one millinat. Both excluded fits lost to their respective initial projections on technical queries. Comparisons against leaving the reader alone remained unresolved. The 32 decisions comprise 12 gains, 2 harms and 18 unresolved. The panels were examined previously and the checks do not capture every dependence between sources, groups and fits.

[Every contrast and start](contrasts.csv) · [Forecasts by site and objective](summary.csv) · [Denominators](units.csv). Only 244 Web and 285 technical positions qualified here. Average losses over assignments before reporting results. Token perplexity includes unchanged positions and exponentiates the mean log loss. Independent replay checked all 84 rosters, 1,713,960 evaluation entries, twelve refits and every decision.

## 3 · How much could the best assignment buy?

![Availability of errors and best possible correction under the fixed update rule](support.svg)

Return to the broader [original comparison](../partners/) that needs only three matching hosts. Of 67,927 positions, 1,199 met this requirement. Only **90** also had the right next token among the available examples. They accounted for 66.5% of the attainable upper bound. The other 1,109 positions can still benefit if a past mistake points away from a wrong answer. Simply mixing in local counts hurt log loss on both families.

We gave an oracle the correct answer and allowed a different matching probability for every arrangement. For $m$ available rows, every centered unit edit has the form

$$
d=\\frac{1}{m(m-1)}\\sum_{a<b} g_{ab}(u_a-u_b),\\qquad -1\\le g_{ab}\\le1.
$$

In direction $v$ the maximum dot product $B(v)$ replaces each signed term by $|v^T(u_a-u_b)|$ with the same denominator. If the current edit $d$ saves $F(d)$ in log loss and the corrected forecast has error $w$, the concavity of log probability bounds every feasible gain by $F(d)+B(w)-w^Td$. Take eight steps toward the maximizing signs, testing steps of zero and powers of one half from 1 to 1/32. Retain the best feasible gain and smallest upper bound at each query.

The pooled numerical bracket for the best possible saving is **0.00018458 to 0.00018460 bits per byte**, rounded outwards. Pooled perplexity starts at 233.950 and can reach about 233.861 at best. These values pool by token across the five sites. They differ from the equal-site technical mean above. The [bound](bound/) concerns this fixed memory, centering, matching rule and step size. It does not limit another reader, a different bank or a learned change in scale. The numerical evaluation uses floating point.

[Availability census](fixed.csv) · [Source subsampling](curve.csv) · [Token and byte losses](scores.csv) · [Count controls](intervals.csv) · [Strata](strata.csv)

## Check the evidence

Run `python3 verify.py` for the aggregate arithmetic, proof receipts, constructed example and all 32 decisions. Run `python3 figure.py` to redraw the intervention chart and `node test.cjs` in the repository to check the interactive lesson. The two proof directories include Lean build instructions. The public tables contain aggregates. Repeating the fits or the clustered resampling requires the original inputs and per-query records.
