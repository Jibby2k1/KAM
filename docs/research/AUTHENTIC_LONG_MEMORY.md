# Authentic older text improves frozen predictions on two fresh sources

We held the short-context decoder and its entire input fixed, and changed only what the external count memory could read. The authentic condition adds the actual older text. Its control adds exactly the same number of tokens from a different document in the same publisher role. Both preserve the exact recent token suffix. Donors come from small, separately reserved earlier-date libraries, with nine Statistics Canada releases and three NASA articles. The bootstrap intervals are conditional on those fixed donor libraries.

The CPU custody audit screened 13 historical tape roles and qualified 66 Statistics Canada releases and 52 NASA Science articles before inference. It excluded exact normalized spans and near-duplicate shingles. The two older sealed evaluation roles were excluded throughout. [Statistics Canada Daily](https://www150.statcan.gc.ca/n1/dai-quo/index-eng.htm) · [NASA Earth Science](https://science.nasa.gov/earth/)

![With the decoder fixed, authentic older history lowers perplexity compared with both short history and a same-length donor on Statistics Canada and NASA Science.](../demo/authentic-long-memory.png)

## Held perplexity and token accuracy

Three frozen seeds share 74,537 Statistics Canada targets and 44,688 NASA targets. The intervals resample 22 clustered release groups and 13 clustered NASA publication weeks, with the three seeds paired within each group.

| Source | Short perplexity | Long donor perplexity | Long authentic perplexity | Short → authentic top-1 | Short → authentic top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Statistics Canada | 18.46 | 18.38 | **15.54** | 47.29% → 50.31% | 62.95% → 66.02% |
| NASA Science | 26.95 | 26.99 | **24.15** | 42.21% → 44.28% | 56.96% → 59.06% |

Authentic older text improves log loss over the short history by **172.49 [150.20, 196.10]** millinats per target on statistics and **109.66 [93.17, 129.08]** on science. Relative to the same-length donor, the improvements are **167.89 [145.31, 192.41]** and **111.41 [94.10, 130.94]**. Both sources pass the registered requirement of at least 10 millinats per target over both controls and positive paired intervals and seed signs.

## The extra text has to be useful

We scored a second contrast with the gate fixed to its short-history weight. Changing only the external count distribution still improves over the donor by **100.12 [86.28, 115.05]** and **69.47 [58.83, 81.57]** millinats per target. With a fixed positive gate and local term, the predictive change is the gate weight times the change in the count probability. [Lean proof](DonorIsolation.lean)

About 18% of statistics targets and 17% of science targets acquire a longer matching suffix from the authentic history. Those subsets account for about 81% of the corresponding gains over the same-length donor. When the authentic history offers no positive matching suffix, the statistics role favors donor counts by about 19 millinats per target, and the science contrast is unresolved. The aggregate benefit is concentrated where the new document history supplies useful lexical matches.

CPU custody job 55227768 and all three non-Bala RTX jobs in array 55227797 completed. The experiment validates longer count access as a stronger baseline on two new publisher families. It keeps the local decoder, learned weights and tokenizer fixed, so improvements from a learned reader or different pretraining objective remain open. [Aggregate metrics, source audit, and match-depth strata](AUTHENTIC_LONG_MEMORY_RESULTS.json)
