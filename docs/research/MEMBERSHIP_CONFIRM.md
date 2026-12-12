# Does the shape of a prediction tell us when to use memory?

[Interactive probability triangle](https://www.raulv.dev/KAM/entropy.html) · [Frozen test protocol](MEMBERSHIP_CONFIRM_PROTOCOL.md) · [Independent results](MEMBERSHIP_CONFIRM_RESULTS.json) · [Entropy derivation](ENTROPY_GAP.md) · [Decoder training comparison](NATIVE_CREDIT.md)

**On 63 San Francisco Fed articles, a small model that decides how much to trust memory reduced perplexity from 22.646 to 21.681.** It beat a calibration function with the same 14 fitted coefficients in each of three seeds. Relative to the earlier reader, it improved log loss on hits and worsened it on misses.

[![Three training seeds, 86,961 targets. The full model gains 43.57 millinats per token over the original combined reader. A single entropy difference retains 89.58% of the improvement over a recalibrated baseline.](../demo/entropy-transfer.png)](https://www.raulv.dev/KAM/entropy.html)

## Follow one prediction

Suppose the copier gives the remembered set a 60% chance of containing the next token. Inside that set, the decoder gives three words shares of 50%, 30% and 20%. A trained reader changes the shares to 85%, 10% and 5%. The drop in entropy is 0.511 nats. The small entropy model now assigns the set about 73% probability. It predicts the first word at about 62%, up from 51% with the old 60% estimate and the same reader.

Swap the first two shares in the last step. The entropy and predicted chance of a hit stay fixed. The first word now gets only 7%. Concentration can help decide how much to trust a set. Entropy alone cannot tell which word got the larger share. [Change the shares yourself](https://www.raulv.dev/KAM/entropy.html) using the [three fitted rules](GAP_FITS.json).

## The intervention

The [earlier combined reader](SPLIT_CONFIRM.md) gave the remembered set $S$ the stock copier's probability $m$. It used the learned six-weight forecast $q$ among the remembered tokens and the original conditional forecast $r$ outside. This study replaces $m$ by $n$ while holding $S,q,r$ fixed. For an observed token $y$ with positive conditional probability, a hit indicator $h$ and $0<m,n<1$,

$$
\begin{aligned}
P_n(y)&=\begin{cases}n q(y)&y\in S,\\(1-n)r(y)&y\notin S,\end{cases}\\
\log P_n(y)-\log P_m(y)&=h\log(n/m)+(1-h)\log((1-n)/(1-m)).
\end{aligned}
$$

The gain in token log score is **exactly the gain in binary log score**. The largest observed discrepancy was below $2.3\times 10^{-15}$ nats. Every batch used placeholder labels before gathering the target probability. The first batch was recomputed with a second placeholder. Empty and complete sets retain their deterministic membership, so their change in score is zero.

The baseline fits a piecewise-linear correction to the original log odds using an intercept, a slope and six fixed hinges. The full head adds six standardized features visible at prediction time. They describe the decoder's own support probability, the number of remembered tokens, the entropy of the decoder and learned reader within that set, the total variation distance between those two conditional distributions, and entropy outside the set. The fourteen-coefficient calibration control instead adds six more hinges on the original log odds. Four further controls scramble the entire feature block across fitting hosts within bins of original probability. All test-time features come from the actual prefix.

### What was fixed before the new publisher

The decoder and conditional weights are frozen at the 128-update checkpoint of the [online study](ONLINE_FISHER.md). Seeds 1101, 1102 and 1103 reproduce the recorded weights, optimizer fingerprints and token counts at all four checkpoints. On a separate development collection the membership fits use 109,449 targets from 128 hosts. Another 57,173 targets from 64 hosts select one of five correction strengths. The remaining 53,999 targets from 64 hosts provide an opened diagnostic. The [pilot](MEMBERSHIP_PROTOCOL.md) cleared all 18 comparisons across APNIC and DataCite. Neither source counts as a confirmation. [Opened results](MEMBERSHIP_RESULTS.json)

We then froze every model, including the feature ablations, and tested once on the [San Francisco Fed Economic Letter archive](https://www.frbsf.org/research-and-insights/publications/economic-letter/). The 2025–26 intake covered 64 letters through 10 December 2026. We excluded one declared co-publication before sampling and retained 63 letters on 63 dates across 23 months. Earlier candidate sources failed admission or could not be accessed before any evaluation. This publisher was absent from the recorded domain groups in 39 roles covering 177,815 prior rows. Economic material from other regional Federal Reserve banks had been studied. This is a new publisher within a familiar subject.

At each prediction, the memory set excludes the initial marker and the most recent 96 input tokens. The overlap screen checks the full historical context, recent prefix and target for shared case-folded, whitespace-normalized 64-byte spans or 13-word sequences. Thirty candidates were excluded. The final 756 disjoint 256-byte targets contain **86,961 tokens per seed**. The checks do not establish the absence of unrecorded exposure. Within each letter, some targets also occur in the earlier context of another window. All windows use fixed weights and independent forward passes. We group by date and repeat the analysis with one predetermined window per article.

## Results

| Predictor | Perplexity ↓ | Binary log loss ↓ | Brier score ↓ | Ten-bin calibration error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Earlier combined reader | 22.646 | 0.48402 | 0.16653 | 0.06338 |
| Eight-coefficient odds spline | 22.483 | 0.47678 | 0.16318 | 0.04013 |
| Fourteen-coefficient odds spline | 22.483 | 0.47678 | 0.16318 | 0.04011 |
| Spline plus entropy difference | 21.763 | 0.44424 | — | — |
| Full probability features | **21.681** | **0.44045** | **0.14742** | **0.01478** |

The log loss in this table is for the binary event on all targets. Perplexity is the exponential of token-weighted mean next-token loss averaged over the three fitted seeds. The compact reader's loss and perplexity follow from its paired log gain over the eight-term spline. Its Brier and calibration values are outside the primary aggregate. Calibration error pools predictions across seeds in ten equal-width probability bins.

| Full reader against | Gain per target in millinats | Paired 95% interval | Smallest seed gain |
| --- | ---: | ---: | ---: |
| Earlier combined reader | +43.567 | [38.568, 48.801] | +43.109 |
| Fourteen-coefficient odds spline | +36.333 | [32.183, 40.597] | +35.685 |
| Closest of four shuffled controls by mean | +35.621 | [31.594, 39.798] | +33.670 |
| Refit omitting the three entropy features | +6.487 | [5.666, 7.333] | +6.347 |
| Spline plus entropy difference | +3.784 | [3.021, 4.599] | +3.718 |

The primary rule required a gain of 5 millinats against the earlier reader and 1 against each fitted control in every seed, with a positive lower interval endpoint for every comparison. **All nine passed.** The final two rows describe secondary contrasts. Intervals use 4,000 paired publication-date draws with replacement, holding seeds together and weighting by target count. They describe sampling variation among these dates for these fitted models. The highest-scoring shuffled control is displayed to summarize the four prespecified comparisons. Its interval is marginal.

- **Dependence checks.** The gain over the prior combined reader was +48.421 [38.116, 59.549] on the first admitted window of each letter, 7,310 targets. Against the equal-size spline the first-window gain was +39.269 [30.745, 48.636]. Resampling whole months on the original panel gave [37.673, 48.480]. Every seed kept every primary point margin after removing any one date or month. In a descriptive check, all 63 letters improved against the combined reader under each seed. The three fits share the same 63 letters.
- **Misses.** Hits contributed +66.887 millinats per total target and misses contributed −23.320. The corresponding conditional figures are +92.41 per hit and −84.43 per miss. Of 86,961 targets, 62,941 were hits. The separate criterion requiring nonnegative mean gains in both groups failed.
- **Scope.** This 4.26% relative perplexity reduction concerns an external memory readout. The earlier 5.58% result was measured on SRON with different controls. The percentages cannot be compounded. The [matched training intervention](NATIVE_CREDIT.md) found no reliable standalone gain.

## What does a single number explain?

We [refit all 64 feature subsets](FEATURE_COALITIONS_PROTOCOL.md). The one-number alternative adds only $H(p)-H(q)$ to the eight-coefficient spline, where $p$ and $q$ are the decoder and learned token distributions inside memory. Its fitted slopes before clipping are +0.731, +0.754 and +0.720 per nat. At fixed starting odds, a larger native-minus-reader entropy gap raises the predicted chance of a hit until the correction saturates.

| Source | Full gain over spline | Entropy difference over spline | Share retained |
| --- | ---: | ---: | ---: |
| APNIC, opened | 20.668 | 19.079 | 92.31% |
| DataCite, opened | 27.998 | 25.211 | 90.04% |
| San Francisco Fed, independent | 36.332 | 32.548 | **89.58%** |

The compact alternative missed its 90% rule on the new publisher. In an exploratory paired bootstrap by date, its gain minus 90% of the full gain was −0.151 [−0.795, +0.484] millinats. The size of the shortfall remains uncertain. The share is a ratio of mean log gains against the same odds spline. It is neither variance explained nor a share of mutual information. [All opened subset scores](FEATURE_COALITIONS.json)

To see why a single-feature number can look large, start with the plain spline. Adding the disagreement feature alone gains 29.018 millinats on the new publisher. Removing that same feature from the full fit costs just 0.549. Other features can supply similar evidence. Averaging each marginal gain over all 720 feature orders assigns 16.40 millinats to reader entropy and 13.70 to disagreement. These Shapley values describe fitted predictions. They depend on the other features and on the procedure for refitting them.

## Two follow-up questions

- **Does the model use the direction of the entropy signal?** We replaced it by a constant, a reflection and a matched permutation on previously opened data. The correct signal beat all three. A new [reversal calculation](GAP_INTERVENTION.md) shows why the reversal penalty alone overstates the benefit.
- **Can changing the mix erase the gain?** Against the earlier reader, all 63 letters gained overall and lost on misses after averaging the fits. No mixture of whole letters erases the gain. Splitting each letter into hits and misses makes a tie possible at a minimum KL divergence of 0.1201 nats. [Plot every letter and derive the closest tie](FINITE_SHIFT.md)

A separate [test of the copy gate](MIXTURE_BOUNDARY.md) shows how much of the gain on the opened publishers survives when the reader can only increase the remembered set’s probability.

## Reproduction and limits

[Run the CPU example](odds_example/README.md) to compare additive and signed-product predictors and audit the two discovery publishers. The [calibration code](odds_example/coalition.py) enumerates the subsets. Run the [aggregate and figure check](entropy_report.py) beside the published JSON files using Python, NumPy and Matplotlib. It independently enumerates all feature orderings, checks binary accounting, verifies the thresholds and recreates the figure. The group tapes, source prose and model checkpoints remain private. The public files cannot reproduce the original natural-text forward passes by themselves.

The [finite information proof](NESTED_REGRET.md) separates information gained from error in fitting a predictor. The [entropy proof](ENTROPY_GAP.md) explains why a change in concentration cannot determine which word is correct. The [signed interaction](SIGNED_ODDS.md) gives a case where a product is exactly sufficient, yet its [direct text substitution](odds_example/README.md) failed. Together these results support using forecast shape for the membership decision in this reader. A general advantage over matched dot attention or a better pretraining optimizer remains unestablished.
