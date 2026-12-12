# Can a gate learn when to copy?

[Interactive example](https://www.raulv.dev/KAM/overlap.html) · [Film and transcript](component-overlap-transcript.md) · [Study protocol](MATCHED_GATES_PROTOCOL.md) · [Results](MATCHED_GATES_RESULTS.json) · [Swap experiment](GATE_SWAP.md)

**A learned gate paired with the original copy votes predicted best on 65 new cultural essays.** It reduced perplexity from 35.437 for the flexible reader to 35.247. Perplexity fell by about half a percent. The surprising part is what happened when we exchanged the pieces. Using the winning gate alone hurt. Using its votes alone hurt more. Using them together helped.

![A paired loss reduction against all three alternatives, alongside the fraction of component Fisher information that the word reveals under each gate.](../demo/gate-transfer.png)

## The two decisions

Imagine that earlier paragraphs mention *silver*, *glass* and *paper*. Memory can supply a distribution over those words. The decoder can also predict them on its own. A gate with probability 10% of choosing memory can give the set far more than 10% probability. If the decoder already gives the set 60%, mixing in memory at 10% gives $0.90(0.60)+0.10=0.64$. The remaining question is how much of that 64% belongs to each word.

The [earlier projection](MIXTURE_PROJECTION.md) constructed a feasible prediction from the entire flexible forecast. A practical question remained. What happens if four gates learn their own rules from the same inputs?

* **Free** predicts the probability of a memory hit directly. It uses a learned distribution among remembered words and the decoder’s conditional distribution elsewhere.
* **Floor** uses those same within-group distributions. It starts from the decoder’s probability of a hit and can only increase it.
* **Reweighted mix** takes a convex combination of the decoder and the learned memory distribution. The decoder still contributes to each remembered word.
* **Original votes** mixes the decoder with the earlier copier’s normalized votes. Those votes already include frozen edits. The gate still sees features computed from the learned distribution, including entropy and disagreement.

Each arm fits 14 coefficients to full token likelihood. A subsequent [training design check](MIXTURE_SPECTRUM.md#fourteen-coefficients-and-thirteen-directions) found 13 independent columns in every arm because one hinge duplicated the standardized log odds. The frozen decoder, support, six learned coefficients for the memory distribution, input features, five optimizer starts, regularization, calibration budget and evaluation prefixes are shared. Across all 60 solves the largest final penalized gradient component was below $7.2\times10^{-11}$. Every fitted model selected full strength. This checks numerical stationarity. Different offsets and probability maps still change effective regularization. [Exact fitting specification](GATE_FIT.md) · [Why the same weight can have a different effect](MIXTURE_WARP.md)

## Held publisher

We fit on 109,449 tokens from 128 web hosts and selected deployment strength on 57,173 tokens from 64 other hosts. Each fit used the paired decoder checkpoint after 128 updates. All gate parameters and the decision rule were frozen before evaluation on [The Public Domain Review](https://publicdomainreview.org/essays/). This comparison changes the publisher and genre. It cannot answer how the model would perform on future articles.

We screened 101 indexed essays, retaining 65 with clear text-level CC BY-SA 4.0 grants and unambiguous prose extraction under the [publisher's reuse guidance](https://publicdomainreview.org/reusing-material/). We excluded 34 without the required explicit grant and two with ambiguous paragraph markup. Excluding the domain and screening for normalized 64-byte and 13-word overlaps covered 178,571 records in 40 prior roles. One candidate window was removed. The retained essays span January 2022 to November 2026. The checks cover the recorded archive and cannot rule out unrecorded exposures.

There were 780 windows of 256 target bytes, **95,047 predicted tokens per seed**, 65,348 hits and 29,699 misses. Every target was eligible. The window excludes the start marker and the most recent 96 input positions from memory. Membership records whether the token type is available. It does not identify its source. All three fitted seeds saw the same 65 essays. Perplexity exponentiates the mean model loss over tokens and seeds.

| System | Token loss, nats ↓ | Perplexity ↓ | Hit log loss ↓ | Hit calibration error ↓ |
|---|---:|---:|---:|---:|
| Frozen decoder | 3.789405 | 44.230 | 0.50890 | 0.06899 |
| Original fixed copier | 3.610385 | 36.980 | 0.48949 | 0.00859 |
| Combined reader with fixed hit probability | 3.575211 | 35.702 | 0.48949 | 0.00859 |
| Free | 3.567754 | 35.437 | 0.48204 | 0.01793 |
| Floor | 3.566914 | 35.407 | **0.48120** | 0.01465 |
| Reweighted mix | 3.567142 | 35.415 | 0.48394 | 0.02745 |
| Original votes with fitted gate | **3.562392** | **35.247** | 0.48226 | 0.01614 |
| Projection of free, secondary | 3.565495 | 35.357 | 0.48221 | 0.02137 |

Calibration error uses ten equal-width probability bins pooled across seeds. The fixed hit estimate had smaller binned error than the fitted gates. Better overall log score and better binned calibration are separate outcomes.

### All six primary comparisons

A positive number favors the first model. Units are millinats per total target. Each row required at least one millinat in every seed and a two-sided interval strictly on the same side of zero, adjusted over six pairs. We used 24,000 paired publication-date resamples, carrying the three seeds together and recomputing the target denominator. The Bonferroni intervals describe date sampling conditional on the three fits. They do not establish a one-millinat population margin.

| First versus second | Mean gain | Adjusted interval | Decision |
|---|---:|---:|---|
| Original votes vs free | +5.362 | [3.263, 7.439] | Pass |
| Original votes vs floor | +4.522 | [2.614, 6.450] | Pass |
| Original votes vs reweighted mix | +4.750 | [2.632, 6.969] | Pass |
| Floor vs free | +0.840 | [0.387, 1.281] | Missed seed margin |
| Reweighted mix vs free | +0.612 | [−1.769, 2.827] | Unresolved |
| Floor vs reweighted mix | +0.228 | [−1.864, 2.447] | Unresolved |

Original votes also cleared the separate five-millinat rule against each fixed reference in every seed. Grouping by 45 months or 56 connected author groups retained the three primary wins. Targets were disjoint, but 436 of 780 occurred in another prefix of the same essay. Forward passes were independent and weights stayed fixed. With just the first stored window per essay, 7,889 targets, original votes still led all three in mean score. The adjusted interval against reweighted mix widened to [−0.276, 11.501]. That subset had no unique winner.

## A change in what transfers

| Panel | Targets / groups | Free | Floor | Reweighted mix | Original votes |
|---|---:|---:|---:|---:|---:|
| Web diagnostic | 53,999 / 64 | 25.490 | 25.457 | 25.468 | 25.416 |
| APNIC | 68,510 / 44 | 26.827 | 26.801 | 27.118 | 26.847 |
| DataCite | 36,896 / 31 | 25.740 | 25.726 | 26.191 | 25.827 |
| New cultural essays | 95,047 / 65 | 35.437 | 35.407 | 35.415 | 35.247 |

The first three panels had been examined earlier. None had a unique winner by the same margins. All comparisons are within rows. The result on essays cannot be added to the [San Francisco Fed improvement](MEMBERSHIP_CONFIRM.md) on a different source.

On the essays the fitted original votes lost 17.460 millinats on hits relative to free, but gained 22.822 on misses, both per total token. The net gain of 5.362 can also be split by prediction task. The hit decision cost 0.223 while the choice of word within the group saved 5.585. The two decompositions classify the same log score in different ways.

![Both isolated changes hurt while their combination improves the final score.](../demo/gate-swap.png)

**Why could a weaker single part help?** The reweighted distribution and original copy votes put different amounts of probability on individual words. Their fitted gates assigned memory an average of 28.65% and 11.12% respectively. After seeing the result, we crossed the gates and distributions without changing their features. The interaction was positive on all 65 dates. The [four cell scores, both swap orders and determinant proof](GATE_SWAP.md) explain how this can happen. That exploratory intervention cannot identify which training features were necessary. The [next experiment](GATE_CUES.md) replaces the two features from the learned distribution and fits each gate again.

## Information is about a particular decision

In the free model a token reveals which side of its split it came from. In an ordinary mixture both components can generate the same word. On the essay prefixes, the free, floor, reweighted and original-vote gates retained respectively 100%, 15.6%, 20.1% and 59.3% of their own complete-component Fisher information. These are ratios of sums. The corresponding model-implied mutual information between hidden component and token averaged 0.673, 0.125, 0.171 and 0.211 bits per prefix. The hidden variable has a different meaning in the free model. These measurements quantify distinguishability under each model. They give no ordering of real prediction quality.

[Derive the information split](GATE_INFORMATION.md) · [Scalar EM dynamics](MIXTURE_CURVATURE.md) · [All 14 fitted directions](MIXTURE_SPECTRUM.md) · [Optimizer test](GATE_ADAM.md)

## Reproducibility and scope

Three RTX PRO 6000 runs reconstructed the frozen state and held forecasts. The first 990 predictions per seed were checked with a second placeholder label. The independent full-vocabulary and scalar implementations agreed on observed log probabilities and masses within $10^{-9}$. All 18 fitted pairwise intervals on the earlier panels and all six on the essays were recomputed from grouped scores by a second implementation. [Aggregate results and hashes](MATCHED_GATES_RESULTS.json) · [Figure code](matched_gate_plots.py) · [CPU tests](gate_example/README.md)

The release includes aggregates, numerical examples and formal proofs. Repeating the full runs requires the private checkpoints, tapes and grouped observations. This is a result about memory readouts with a frozen decoder on one independent publisher. It establishes neither an advantage over matched dot attention nor an improvement in standalone pretraining.
