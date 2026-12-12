# How to separate a feature from its fitted weight

[Results](GATE_CUES.md) · [Gate definitions](GATE_FIT.md) · [CPU examples](gate_example/README.md) · [Information bound](CUE_BOUND.md) · [Gate switch identity](CUE_ALIGNMENT.md)

This is a public account of the locked comparison. The four earlier panels had been examined. Their effects are exploratory. We fixed the model family and the decision rule before the new publisher was scored. The directional derivatives, which describe a move between two predictions, were added as descriptive checks before accessing new outcomes.

## What changes

For a given prefix write $p$ for the native decoder distribution and $c$ for normalized memory votes after the frozen edits. Memory covers the set $S$ where $c$ is positive. Write $u=p(\cdot\mid S)$, $b=p(S)$ and $a$ for the original copy probability. The fixed copier is $(1-a)p+ac$. Its probability of a memory hit is $s=b+(1-b)a$.

For any distribution $f$ on $S$, compute the **entropy** $H(f)=-\sum f_i\log f_i$ in nats and its **disagreement** with the decoder inside memory, $\mathrm{TV}(f,u)=\frac12\sum|f_i-u_i|$. Only two of the fitted gate's 14 input columns change. All other descriptors, including decoder confidence, support size and log-odds features, stay fixed. The reference design has [13 independent training columns](MIXTURE_SPECTRUM.md#fourteen-coefficients-and-thirteen-directions).

| Inputs to replace the two columns | Meaning |
|---|---|
| Learned, the reference | Entropy and disagreement of the learned conditional $h$ |
| Before tilt | Same two quantities for the corrected base before the six fitted weights change its probabilities |
| Stock mix | Same quantities for the original copier conditioned on memory |
| Votes | Same quantities for $c$ |
| Peak and concentration | $\max_i c_i$ and $\sum_i c_i^2$ |
| Drop both | Two constants, reducing effective training rank to 11 |
| Change entropy | $H(c)$ with disagreement still from $h$ |
| Change disagreement | $H(h)$ with disagreement from $c$ |
| Linear entropy | Weighted average of decoder and vote entropies with stock disagreement |

The first four alternatives and dropping both define the five primary comparisons against learned features **on the original-vote output law alone**. Each prediction is $(1-g)p+gc$. The gate predicts $g$ with its fitted coefficients. All arms have access to the same prefix. Within each gate family the component distributions stay fixed. Fitted shares may change. These conditional formulas apply where $0<b<1$. The original-vote gate falls back to the fixed copier when memory is empty or covers the vocabulary.

### Why these replacements differ

Within memory the stock distribution is $d=(1-w)u+wc$ with $w=a/s$. Its disagreement is exactly $w\mathrm{TV}(c,u)$. Its entropy is at least the linear interpolation. The difference is a weighted Jensen–Shannon divergence.

$$
H(d)-[(1-w)H(u)+wH(c)]=(1-w)D(u\Vert d)+wD(c\Vert d).
$$

Thus the stock features allow a simple linear gate to use nonlinear functions of the original evidence. The corrected base uses an additional frozen, prefix-dependent mixing factor. The learned conditional then changes relative probabilities inside that base. The corrected base itself already uses vote entropy. The feature swap isolates the gate’s explicit inputs. It cannot attribute an effect to every use of entropy upstream.

## Three different interventions

1. **Keep the weights.** Supply a new entropy and disagreement using the original learned-feature means, scales and gate coefficients. A distribution shift can make this costly.
2. **Match the scale.** Center and divide by the new pair’s training standard deviations while keeping the original coefficients. This removes a change of units but leaves the original gate's dependence on the old descriptors.
3. **Fit again.** Re-estimate all coefficients and calibration on their original, disjoint roles. This asks whether the gate can learn to work without the old descriptors.

For the fixed-weight comparison, also replace the standardized pair by its training mean, separately or together. Permute the pair in a cycle within each source group and log-base-two support-size bin. Use the same donor for native entropy on and off memory, matching the two-dimensional standardized displacement row by row. Leave both unchanged when either displacement vanishes. Another sham rotates the vote replacement into a random direction of the same length and averages the losses for both signs. The random generator uses seed 731951. These retrospective controls can use other contexts. Only the fitted alternatives are proposed for inference. Equal distances in feature space can still move the gate by different amounts.

## What was held fixed

Each seed used the same 128 fitted web hosts (109,449 tokens), 64 calibration hosts (57,173 tokens) and the same age-128 decoder in every condition. The three seeds were 1101, 1102 and 1103. Each of the nine designs was crossed with the same four output laws. All 540 optimizations from five starts had to pass the original [stationarity checks](GATE_FIT.md). We used fit-only standardization, the same ridge penalty, clipping rule and five calibration strengths. No architecture, normalization or threshold was selected on the diagnostic hosts or on the independent source.

GPU replays used placeholder labels to compute the predictive laws before gathering the observed words. The previously stored inputs and target probabilities had to match exactly. Each first batch was recomputed with a different placeholder. The reference gate's scores had to reproduce the original losses by group. A separate [implementation](gate_example/standalone.py) takes only native probabilities, normalized edited votes, the original copy share and frozen parameters. For the vote, stock, peak and blank replacements we required its mass and observed log probabilities to match within $10^{-9}$ on the new publisher. This is a functional check. It does not establish a latency or training benefit.

## Source and uncertainty

We screened [The Appendix](https://theappendix.net/issues/), an archive of narrative history, using its [reuse terms](https://theappendix.net/colophon/). We sampled 16 eligible links per issue in deterministic hash order. Of 128 candidates, 84 articles survived author, format, prose, date, length and overlap checks. We excluded two author matches with the previous essay panel. One other publisher was ruled out before sampling because its domain appeared in 12 prior training records. The source screen covered 179,351 rows in 41 recorded roles, including the previous essay set, using domain checks and normalized 64-byte and 13-word fingerprints. The screen cannot rule out all prior exposure.

The sample spans 21 December 2012 to 16 December 2014. It includes 84 dates, 25 months, 76 connected byline groups and eight issues. It tests a change of publisher into an older archive. The main comparison uses all 987 retained windows, each with 256 target bytes, and 120,597 token predictions per seed. Targets did not overlap, though 604 windows had their target bytes appear in another prefix of the same article. We scored each window separately in a batch with frozen weights. We checked the first stored window of each article separately.

For each comparison define gain as the reference loss minus the replacement loss in millinats per **total token**. Use the same three seeds within a cluster, recompute denominators on every draw and use 24,000 whole-date bootstrap resamples with PCG64 seed 731952. Primary intervals use the 0.5th and 99.5th percentiles, a Bonferroni adjustment over five paired comparisons. The intervals condition on these fitted seeds. The one-millinat margin corresponds to approximately 0.1% in relative perplexity.

* A material improvement requires at least +1 in every seed and a positive lower endpoint. Apply the mirror rule for a material loss. This tests a seed margin plus an interval against zero. It does not establish a population effect above one millinat.
* Noninferiority of the replacement requires a lower endpoint above −1 and all three seeds above −1. Practical equivalence requires the interval and each seed strictly inside the band from −1 to +1.
* Other comparisons remain unresolved at the relevant threshold. A failure to detect a difference cannot establish equivalence.

We also resampled whole months, connected bylines and issues, and separately analyzed first windows. With only eight issues, the issue grouping is a coarse sensitivity check. The lower-repetition slice was fixed from the earlier essays. Count 96 minus the number of distinct IDs among the final 96 prefix tokens before scoring each window. Keep windows strictly below the earlier equal-article mean of 119/3. This statistic uses no continuation. The slice does not replace the main comparison. Secondary contrasts and directional derivatives use unadjusted paired 95% intervals.

The public aggregates and generated examples allow checks of the mathematics, code and plotted comparisons. Repeating the full corpus runs requires the private source and group records, training data and checkpoints.

## Audit trail

The SHA-256 digest of the held input manifest was `a2d03beb83941487e15ad415f42d62bc2db09cd5714a9cb8ab927b69ed6b0c05`. The locked source record digest was `723cd47d15ac7b051ff4b6815ed168ff81ec48524f762b4e745a899245dfb556`. The [held aggregate](CUE_HELD_RESULTS.json) also carries the data seal, coefficient hashes and score record hashes. These identify the internal freeze. This public account was written after the run.

The original working plan preferred a less repetitive publisher. The qualifying archive had slightly more repeated tokens on average. We kept the full source as specified and report the lower-repetition slice separately. We recorded the midpoint, endpoint derivatives and full gain on all retained targets as secondary diagnostics before scoring. The paired contrast of the midpoint against Peak and the [bound on the optimum](CUE_OPTIMUM.md) are retrospective. Subset midpoint scores were never collected.

In the aggregate files, `raw` indicates a mixture with the edited votes. `gains` compares each replacement with the fitted learned inputs of its own gate family. Positive values favor the replacement. In `references`, positive values favor the learned-input vote gate over the listed comparator. `within` gives the first model’s gain over the second. A hit means that memory contained the observed token type. The two terms of the log score are the probability of membership or absence and the probability of the target conditional on that event. Each term is summed over tokens and divided by the full target count. Perplexity is the exponential of the mean token loss across all targets and three seeds.
