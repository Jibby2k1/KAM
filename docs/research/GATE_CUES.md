# What does the gate need to know about memory?

[Interactive lesson](https://www.raulv.dev/KAM/cue-bound.html) · [32-second film](https://www.raulv.dev/KAM/cue-bound.html#film) · [Protocol](GATE_CUE_PROTOCOL.md) · [Full held results](CUE_HELD_RESULTS.json) · [Scorecard](BENCHMARKS.md)

**On 84 new articles, two simple measures of the copy votes beat two summaries from a learned distribution.** We kept the decoder and the votes fixed. We changed the way a small gate sees them and fitted the gate again. Perplexity fell from **32.787 to 32.730**, about **0.17%**. The more interesting result is where the change helped and why a blend worked even better.

![Five paired comparisons with intervals, the measured midpoint and bounds for the score between two gates](../demo/gate-cue-transfer.png)

## From a memory read to a prediction

Suppose memory votes for three words with shares 70%, 20% and 10%. The largest share is **0.70**. The probability that two independent votes agree is **0.54**, since $0.7^2+0.2^2+0.1^2=0.54$. These numbers describe how sharply the votes concentrate. A tie between two strong candidates can look different from one clear favorite.

The [previous experiment](MATCHED_GATES.md) favored the original edited votes on essays. Yet its gate still depended on a learned distribution among remembered words. The gate read that distribution’s entropy and its disagreement with the decoder. We asked whether those particular calculations were necessary. We replaced only those two inputs with the maximum share and the agreement probability. Call this **Peak**.

All gate variants here mix the same decoder $p$ with the same edited votes $c$ to predict $(1-a)p+ac$. They learn different copy shares $a$. Peak retains the other features, including native entropy. The agreement probability is also $\exp(-H_2(c))$, where $H_2$ is Rényi entropy of order two. Feeding the probability to a linear model has a different effect from feeding its logarithm. This comparison changes the feature pair together and cannot assign the gain to either feature alone.

## Independent publisher

We fitted on 128 web hosts, calibrated on 64 others, and froze the comparisons before scoring [The Appendix](https://theappendix.net/issues/), a history journal. There were **987 windows, 84 dates and 120,597 target tokens per seed**. These are the same targets in three runs. The 2012–2014 archive tests a different publisher and genre. It does not test future dates or independence from every potential source of training exposure. See the [source screen and decision rules](GATE_CUE_PROTOCOL.md#source-and-uncertainty).

Gain is the reduction in natural log loss in millinats per total target. Higher is better. Each interval resamples dates jointly across the three fits 24,000 times. We adjusted the five intervals for a familywise 95% level. Our improvement rule required at least +1 in **every** seed and an adjusted lower endpoint above zero. This does not certify a population gain of at least one.

| Inputs to the same vote gate | Loss ↓ | Perplexity ↓ | Gain | Adjusted interval | Decision |
|---|---:|---:|---:|---:|---|
| Learned entropy and disagreement | 3.490023 | 32.787 | 0 | Reference | Reference |
| Peak and concentration | **3.488295** | **32.730** | **+1.728** | [+0.192, +3.397] | Peak wins |
| Vote entropy and disagreement | 3.490696 | 32.809 | −0.673 | [−1.842, +0.492] | Unresolved |
| Corrected base before the learned tilt | 3.495980 | 32.983 | −5.957 | [−6.589, −5.359] | Learned wins |
| Original fixed mixture inside memory | 3.496191 | 32.990 | −6.168 | [−7.057, −5.286] | Learned wins |
| Drop both | 3.530687 | 34.147 | −40.665 | [−45.569, −36.114] | Learned wins |

Peak gained **+1.577, +1.604 and +2.001** across seeds. It won on 49 of 84 dates after averaging seeds. The direct vote entropy replacement did not meet the noninferiority rule. No alternative met the equivalence criterion. Dropping both cues reduces design rank from 13 to 11. The four two-feature replacements preserve rank.

**What transferred?** The original vote gate with learned inputs again beat the three [other fitted readers](MATCHED_GATES.md#the-two-decisions). Their perplexities were 32.987 for Free, 32.953 for Floor and 32.955 for Reweighted mix. For scale, the frozen decoder scored 42.655, the fixed copier 34.699 and the combined reader with fixed membership 33.364. These comparisons are secondary. Most of the gain over the decoder was already present before the two-input change.

**How dependent is this on the sample?** Peak’s adjusted interval stayed positive with 25 months [+0.285, +3.234], 76 connected byline groups [+0.108, +3.439] and eight issues [+0.396, +3.124]. Eight issues give a coarse check. Using just the first window of each article left 10,235 targets and an unresolved +1.107 [−3.736, +5.733]. All intervals condition on three trained seeds.

The new source averaged 40.63 repeated positions among the last 96 prefix tokens versus 39.67 on the prior essays, using equal article weights. The prespecified lower-repetition slice covered 391 windows, 82 dates and 47,666 targets. Its exploratory gain was +2.187 [+0.514, +3.907] with an ordinary paired 95% interval. This slice uses some of the same articles as the primary test.

## The gain has a cost

Memory contained the correct token type 83,635 times. It missed 36,962 times. Peak raised the average copy share from 12.00% to 15.47%. The mean **absolute** change was 7.16 percentage points. Different prefixes moved in different directions. Peak allocated 68.25% of total probability to words in memory, up from 67.52%. The decoder already assigns many of those words probability.

| Two ways to partition the same gain | First contribution | Second contribution | Total |
|---|---:|---:|---:|
| By target availability | Hits +8.366 | Misses −6.639 | +1.728 |
| By prediction task | In/out decision +1.280 | Word within group +0.447 | +1.728 |

The contributions use all targets as denominator, with rounding. The two rows each count the entire gain. Availability refers to a token type. It cannot reveal whether memory supplied the word. The Brier score of the in/out decision fell from 0.162656 to 0.162199. The cost on misses matters whenever a domain contains more genuinely new words.

## A disruption test can mislead

The earlier essays illustrate the danger. Replacing the learned summaries with vote entropy and disagreement cost **154.697** millinats if we held the old coefficients and scale fixed. Recenter and rescale the inputs and the cost fell to 22.832. Fit the gate again and it fell to 0.949. The old coefficients depended on their inputs. That alone cannot establish a need for a particular input representation.

![Fixed, standardized and refitted replacements on four previously examined datasets](../demo/gate-cues.png)

The same pattern appeared on the new source. The three costs were **147.329, 19.739 and 0.673**. A random rotation of the input displacement also cost 139.675. Permuting the original pair within support-size bins and dates cost 90.925, compared with 28.433 for a matched displacement of two other features. All 120,597 rows per seed had matched displacements. The gates themselves moved by different amounts. These controls diagnose sensitivity. They cannot establish the unique value of the original cues.

Changing entropy alone and refitting gained 1.698. Changing disagreement alone lost 1.658. These secondary results leave the contribution of each part of Peak open. [Original panel scores](CUE_RESULTS.json) · [Precise interventions](GATE_CUE_PROTOCOL.md#three-different-interventions)

## Why two gates can beat either alone

The prespecified secondary calculation averaged **copy shares** from the learned gate and Peak before scoring. That midpoint achieved perplexity **32.655**. It gained **4.019** [3.358, 4.726] against learned cues and **2.291** [1.701, 2.859] against Peak, with ordinary paired 95% intervals. The latter contrast is retrospective. Both remained positive by month, byline and issue. Separate first-window and lower-repetition midpoint records are unavailable. The blend requires both predictions.

The initial slope toward Peak was +15.217. At the other end it was −11.832. A full move gained 1.728 after paying 13.489 in curvature cost. For vote entropy and disagreement, a positive initial slope of +7.694 became a full gain of −0.673. This is why a useful direction can still be a poor full switch. [Derive the two slopes](CUE_ALIGNMENT.md)

**A geometric limit on tuning.** On these rows, halfway already captures at least 97.1% of the largest gain over learned cues attainable by any common mixture weight on this segment. The maximum lies between 54.66% and 61.54% weight on Peak. We derived those bounds after seeing the results. They concern this fixed set of predictions and give no guarantee for a new publisher. [Prove the midpoint identity](CUE_MIDPOINT.md) · [Derive the limits from four scalars](CUE_OPTIMUM.md) · [Inspect the paired scores](midpoint_example/MIDPOINT.json)

## How much information did the gate learn?

The prediction gain is evidence that the representation matters for a small fitted gate. Every summary here is a deterministic function of the prefix and frozen model. Given all that information, the summary adds no new observation. A gate with limited features can still find one calculation easier to use.

The [finite information bound](CUE_BOUND.md) separates the possible gain from an informative cue and the room to repair a weak baseline. In a two-word example an independent coin carries zero information, yet correcting the starting forecast saves 0.08718 nats per word. [Change the forecast yourself](https://www.raulv.dev/KAM/cue-bound.html) or [watch the calculation](https://www.raulv.dev/KAM/cue-bound.html#film).

## Reproducibility and limits

All 540 numerical solves met the stationarity checks. The old reference reproduced all four earlier panel scores by group. An independent implementation of four gates that do not require the learned distribution reproduced observed log probabilities and memory masses with maximum discrepancy below $6.4\times10^{-14}$. A second reduction from grouped records checked effect signs, denominators, intervals, decompositions and decision flags. Nine first-attempt GPU replays failed when a receipt writer tried to read a dropped group column. We discarded those outputs and repeated all nine before fitting, without changing the comparison or source.

The public release includes [CPU checks](gate_example/README.md), [exploratory figure code](gate_cue_plot.py), [held figure code](gate_cue_transfer_plot.py), [midpoint checks](midpoint_example/README.md), and aggregate scores with hashes. Raw texts, grouped records and training checkpoints are outside this release. The claim concerns a fitted memory readout and a frozen decoder after 128 updates. It does not establish better standalone pretraining, a speedup, or superiority over matched dot attention.

[Follow these gates back through four earlier checkpoints](GATE_LEARNING.md) to separate gains relative to another model from gains over time.

[Independent test of the fixed average](FORECAST_BLEND.md) · On a different publisher the same average beat both gates, including matched two-gate controls. Its advantage over Peak came almost entirely on misses.
