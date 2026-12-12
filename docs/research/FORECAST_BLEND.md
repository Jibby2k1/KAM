# Two views of memory help for different reasons

[Interactive geometric example](https://www.raulv.dev/KAM/forecast-geometry.html) · [36-second film](https://www.raulv.dev/KAM/results.html#forecast-film) · [Aggregate results](BLEND.json) · [Figure code](plot_blend.py) · [Vector figure](blend.pdf)

A gate decides how much to trust words seen earlier. One gate looks at how strongly the memory votes favor a particular word. The other summarizes a distribution learned from past predictions. **Taking their average improved log loss on a new publisher even when both competing baselines also used two gates.** The size of the win over the stronger single gate was modest, about 0.34% in perplexity.

![Six positive paired intervals. Against learned cues the average helps most when the word is present. Against Peak almost all of the gain comes when it is absent.](blend.png)

## One question, two controls

The average was a secondary finding on [The Appendix](GATE_CUES.md). Here we fixed the rule and the six comparisons before sampling the next publisher. This is an internally time-ordered protocol, without external registration. The aggregate file records the protocol and source-lock digests. The design uses one decoder after 8,832 updates per seed, the same edited memory votes, and the [same model inputs apart from two summaries](GATE_LEARNING.md). All losses use natural logs. Perplexity is the exponential of mean token loss across three paired fits.

* **L, learned.** Two inputs describe the entropy of the learned conditional distribution within memory and its total variation distance from the decoder there. Six previously trained weights contribute to the distribution.
* **P, Peak.** The corresponding inputs are the maximum vote and the sum of squared votes. Both gates have 14 coefficients with training design rank 13.
* **H, halfway.** Average their copy shares. The resulting word probability is exactly the arithmetic average of the two forecasts, since the decoder and vote probabilities are identical in both.

We compared H with each single gate, all fitted with 128 training hosts (109,449 targets). H needs both fits and both feature computations. To control for fitting two gates, we split those hosts into complementary halves A and B of 64 each by a fixed hash. A had 55,279 targets and B had 54,170. We standardized and fitted separately on each half. Each two-gate system used each training host once. All fits used the same 64 calibration hosts and 57,173 calibration positions. All 18 fits across the three seeds selected full strength. We verified the original gates and reconstructed pooled feature moments from the halves. The split matches gate count and examples, with different costs for computing the two kinds of features.

## Held publisher

[Programming Historian](https://programminghistorian.org/en/about) provided English tutorial prose. We removed code blocks and paragraphs containing inline code. Starting from 118 lessons we retained 85 on distinct dates in 2012–2025, across 69 months and 70 connected author groups. The 1,009 paired windows contain **119,083 target tokens per seed**. These are the same targets in all three runs. A previous target can become context for a later forecast in the same lesson. We screened overlap against 180,338 records across 42 prior roles, including The Appendix. Prior author records are incomplete. This tests a publisher and genre change without establishing future-time or universal author independence.

| Forecast | Mean log loss ↓ | Perplexity ↓ | Mean copy share |
|---|---:|---:|---:|
| Decoder | 3.545652 | 34.662 | — |
| Original fixed copier | 3.277171 | 26.501 | — |
| Learned L | 3.215383 | 24.913 | 14.29% |
| Peak P | 3.214267 | 24.885 | 18.35% |
| Half H | **3.210867** | **24.801** | 16.32% |
| L on A, L on B | 3.215382 | 24.913 | 14.28% |
| P on A, P on B | 3.214274 | 24.885 | 18.34% |
| L on A, P on B | 3.210930 | 24.802 | 16.34% |
| P on A, L on B | 3.210831 | 24.800 | 16.28% |

The two budgets answer different questions. We made no choice between split orientations based on these outcomes. Each comparison uses competitor loss minus mixture loss in millinats per total token. A pass required at least +1 in **each seed** and a positive lower endpoint after adjustment for six comparisons. The adjusted intervals do not certify a population gain of at least one.

| Mixture vs comparator | Seed 1101 | 1102 | 1103 | Mean | Adjusted interval |
|---|---:|---:|---:|---:|---:|
| H vs L | 4.414 | 4.424 | 4.710 | 4.516 | [3.651, 5.382] |
| H vs P | 3.497 | 3.562 | 3.142 | 3.400 | [2.600, 4.232] |
| L/P vs L/L | 4.375 | 4.352 | 4.629 | 4.452 | [3.589, 5.321] |
| L/P vs P/P | 3.465 | 3.500 | 3.067 | 3.344 | [2.540, 4.184] |
| P/L vs L/L | 4.420 | 4.465 | 4.766 | 4.551 | [3.677, 5.420] |
| P/L vs P/P | 3.510 | 3.614 | 3.204 | 3.443 | [2.646, 4.274] |

In each split row the first letter uses A and the second B. We used 24,000 paired whole-date bootstrap draws with PCG64 seed 731953, recomputed token denominators, all seeds together and two-sided Bonferroni tails of 0.025/6. These percentile intervals condition on the three fits and one publisher. The smallest adjusted lower endpoint across the six stayed positive when grouping instead by month (+2.567), connected byline (+2.527) or taking only the first window of each lesson (+1.258 on 10,014 targets). These are sensitivity checks.

## Why the halfway forecast helps

There were 84,702 hits and 34,381 misses. Against L the mixture gained **5.830 on hits** and gave back 1.314 on misses. Against P it gained **3.392 on misses** and only 0.009 on hits. Both contributions use all 119,083 tokens as denominator. Totals use unrounded values. These descriptive differences reveal how the improvement was distributed. They do not identify a unique causal feature.

For one actual next token, let $a$ and $b$ be its two predicted probabilities and $r=(b-a)/(a+b)$. The average probability always lies between them. But scoring happens after taking a logarithm. The mean score at halfway exceeds the average of the two mean scores by $J=-\tfrac12\mathbb E\log(1-r^2)$. To beat the stronger endpoint it must also cover half the absolute difference between the two mean scores. Here the calculation is

$$
\underbrace{3.958}_{\text{bonus}}-\underbrace{0.558}_{\text{half the gap}}
=\underbrace{3.400}_{\text{gain over Peak}}
\quad\text{millinats per token}.
$$

The [stationary point bound](CUE_STATIONARY.md) gives another check. The endpoint slopes of mean log score are +0.018085 and −0.015968 nats per unit of Peak weight. The midpoint slope is +0.00114935 and the mean square of $r$ is 0.0074158. Inserting those measured values brackets the empirical optimum between **53.59% and 54.21%** Peak, rounded outward. Integrating the [slope envelopes](CUE_OPTIMUM.md) limits further reward to 0.0211–0.0235 millinats per token. The previous publisher’s sample bracket began at 54.66%. Even the location changes. The ordinary 95% interval for the new midpoint slope includes zero. Halfway was fixed in advance and remains the evaluated rule.

[Aggregate data](BLEND.json) use natural units for geometry, millinats for test gains and the fraction of the **second** named member for each stationary bound. For the P/L split, the second member is learned. We checked the full-vocabulary and scalar implementations, placeholder labels and two independent reductions. The latter agreed to within $4\times10^{-14}$ across 2,560 comparisons. Aggregate outputs support checking arithmetic and rebuilding plots. Recomputing the bootstrap requires the private grouped records.

The experiment changes the readout of a frozen decoder. [Training a decoder with this mixture](DECODER_TEACHER.md) gave a different result. Neither comparison establishes an advantage for radial over dot attention.

## Reproduction

Run `python check_forecast.py` from this directory to verify the aggregate arithmetic, decisions, and four proof source hashes against their axiom reports. This check does not recompile Lean or reproduce private model runs. [Verification script](check_forecast.py) · [Film source](forecast_film.py)

The parallel study used 30 single-GPU jobs and 15 CPU jobs on HiPerGator. Eight GPUs ran concurrently at the peak. The scheduler recorded 555 allocated GPU-seconds in total, including replay and checks for these studies. This excludes prior training, CPU analysis and any queue time. It is an accounting figure, with no throughput comparison across methods.
