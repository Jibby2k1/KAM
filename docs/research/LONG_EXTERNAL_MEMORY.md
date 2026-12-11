# How much does longer external history help a fixed decoder?

We gave a count-based memory access to about 1,024 bytes of prefix while the frozen local decoder still received exactly the original 512-byte prefix. Each local forward pass was reused for both memory reads. Both conditions score the same tokens on the previously evaluated BIS speeches and Gutenberg essays. This isolates the effect of external memory from changes to the decoder. Cutting the shorter prefix can change tokenization at its left boundary. In all paired windows, at most the first three short-prefix tokens fall outside the common token suffix.

![Longer marginal count history lowers perplexity on both sources. Most of the loss improvement is attributed to the count distribution, and candidate unions give smaller and less consistent effects.](../demo/long-external-memory.png)

| Source | Scored targets | Short-history perplexity | Longer external-memory perplexity | Log-loss gain (millinats per target) |
| --- | ---: | ---: | ---: | ---: |
| BIS speeches | 28,274 | 26.00 | 23.53 | +99.75 [69.48, 129.43] |
| Gutenberg essays | 46,043 | 26.21 | 25.08 | +43.91 [34.63, 54.90] |

These are marginal backoff comparisons before adding any two-token continuation read. Intervals resample country groups on the speeches and authors on the essays, retaining the three paired decoder seeds. Over 94% of the total gain on each role comes from positions where the two-token continuation read is available at neither length. Longer memory helps ordinary lexical counts across more of the text.

## More useful counts and a larger gate weight

The gate uses statistics of the candidate distribution, so extending history changes both the count probabilities and the fraction assigned to those counts. We crossed the count distribution from each history with the gate weight from each history. Averaging the two orders of substitution assigns **78.30 [56.92, 98.15]** of the 99.75 millinat speech gain to the count distribution and **21.46 [11.67, 32.58]** to the gate weight. The essay breakdown is **39.18 [31.56, 48.62]** for the counts and **4.73 [2.80, 6.71]** for the gate weight.

The two changes interact. On essays, using the larger-history gate weight with the short counts worsens log loss by 3.39 millinats per target. With the longer counts it improves loss by 12.85. The larger weight becomes useful when paired with the better distribution.

## Preserving short-history continuation candidates

Longer history [changes which lexical classes admit the two-token read](COUNT_CONTINUATION_TRANSFER.md#which-targets-enter-and-leave-when-history-grows). The candidate union uses the original distribution if only one history supplies candidates. If both do, it keeps the relative short-history weights and gives novel tokens the mass assigned to them by the longer history. The construction preserves total mass and keeps positive short-history support when the novel mass is below one. [Lean proof](UnionMass.lean)

With the longer marginal count predictor held fixed, the union improves over the native long continuation by **+0.349 [0.016, 0.650] millinats per target** on speeches and **−0.034 [−0.089, 0.028]** on essays. Its gains over the same-support weight remap are +0.154 and +0.244 millinats, below the required +0.3 on both sources. It misses the registered criterion for independent testing.

All three main HPG jobs (55226979) and three count-by-dose diagnostic jobs (55227137) completed on RTX 6000 GPUs without new Bala reservations. The main replay reproduces grouped short-history predictions and the diagnostic reproduces both matched diagonal conditions. This study reuses the two previously scored archives and keeps both decoder weights and decoder context fixed. It establishes a scoped external-memory effect and leaves learned retrieval, pretraining gains and new-source transfer open. [Aggregate results](LONG_EXTERNAL_MEMORY_RESULTS.json)
