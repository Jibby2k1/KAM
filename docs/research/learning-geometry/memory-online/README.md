# When memory is wrong, a Bayesian gate limits the damage

On both previously examined publishers, Bayesian weighting cut the total excess loss on windows hurt by memory by about **70%**. It left the count of losing windows unchanged. Simply halving the weight on memory recovered most of the improvement in average prediction. The evidence for a practical advantage from updating the weight online was insufficient.

![The exact gain curve and the measured savings against plain decoding](bayes.png)

## What happened to average predictions?

At the start of each 64-target window, give equal weight to a frozen dot decoder and the same decoder with a calibrated two-symbol cache. For every prediction, update the weights using only how well the two models predicted the earlier symbols in the window. The static control keeps equal weights throughout, effectively halving the original cache weight each time the cache activates.

| Source | Targets per start | Plain perplexity | Fixed cache | Static half weight | Bayes |
|---|---:|---:|---:|---:|---:|
| APNIC | 36,800 | 69.72 | 67.01 | 66.64 | **66.56** |
| DataCite | 20,480 | 79.07 | 76.06 | 75.55 | **75.50** |

Improvement over plain in millinats per token rose from 39.68 to 46.40 on APNIC and from 38.92 to 46.22 on DataCite. The static control already saved 45.10 and 45.57. Bayes added **1.31 [0.29, 2.39]** and **0.65 [−0.70, 1.98]** millinats over static. This missed the two-millinat secondary threshold on both sources.

## Fewer mistakes or smaller mistakes?

The same 345 of 575 APNIC and 193 of 320 DataCite windows were worse than plain after averaging gains across three starts. Each losing window in each individual start lost less. Summed across losing window-start pairs, harm fell by 70.1% and 70.5%. In millinats per total token, that cost fell from 14.17 to 4.23 on APNIC and from 14.81 to 4.37 on DataCite. Some positive gains also shrank. Their contribution fell from 53.84 to 50.64 and from 53.73 to 50.59. Both primary criteria passed on both publishers, including adjusted lower bounds and all three starts. The rules required more than a quarter reduction in harm and retention of at least 90% of the original net savings.

## Why the sign is fixed

Let P and C denote the plain and fixed-cache probabilities of an observed window, each a product of causal next-symbol probabilities. The posterior weight on the cache before a prediction is C(prefix) divided by P(prefix) + C(prefix). The resulting next-symbol probability is the ratio of the new sum of prefix probabilities to the old sum. Multiplying these ratios cancels all intermediate terms. The initial sum is two. Consequently

    Bayes(window) = (P + C) / 2
    G = log(C / P)
    Bayes gain over plain = log((1 + exp(G)) / 2).

The gain is positive exactly when G is positive. This applies per start. Averaging after the nonlinear transform could change a window's sign across starts, though it never did here. Because the mixture assigns at least half the probability of whichever model scored the window better, its excess loss against that hindsight choice is at most log 2 nats **per window**. The bound resets each window. The static per-token mixture has a different likelihood, a product of separate averages.

## Checks and scope

The decoder, tokenizer, Web and software calibration weights, retained windows and splits match the earlier prose test. No model was fitted on either publisher. The previously analyzed sources contribute 44 and 31 publication dates. Perplexity exponentiates mean token loss across three starts. Intervals use 30,000 paired publication-date bootstrap draws conditional on the starts and fitted weights. The primary family uses a four-way adjustment and the secondary comparison a two-way adjustment. Related publications can reduce effective sample size. The benchmark concerns an external inference-time memory on opened sources. It cannot establish improved pretraining or an advantage for KAM.

Prior fixed-cache savings replayed within 7×10⁻¹⁸ nats per token. An independent sequential replay on every observation agreed within 9×10⁻¹⁴. The window likelihood identity held within 2×10⁻¹⁴. Perturbing suffixes on sampled windows preserved earlier decoder logits exactly. [Scores](scores.csv) · [Paired contrasts](tests.csv)
