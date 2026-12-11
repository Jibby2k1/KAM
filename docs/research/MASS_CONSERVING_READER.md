# Improve copy predictions while preserving the native complement

On 53,999 next-token targets across 64 opened evaluation hosts, a learned within-support mixture lowered native perplexity from **35.671 to 27.827**. It gained **23.276 [21.496, 25.033]** millinats per target over a constant within-support mixture and **16.226 [14.813, 17.631]** over a shuffled-feature model of the same capacity. All effects are positive in the three frozen decoder seeds. Every copy-miss probability is identical to the native decoder's.

![The mass-conserving receiver reduces overall perplexity with zero extra loss on copy misses.](../demo/mass-conserving-reader.png)

Let \(p\) be the frozen native distribution, \(q\) the stock copy mixture, and \(S\) the prefix-visible copy support. Inside \(S\), the edited distribution interpolates between \(p(y)\) and \(p(S)q(y)/q(S)\). Outside \(S\) it assigns \(p(y)\). The second endpoint has the same support mass as \(p\), so any interpolation leaves both total mass and all complement probabilities unchanged. The gate learns how far to move within support from the same native-odds and copy geometry features used by the calibration study. The full-vocabulary HPG checks covered **1,242,319,551** complement entries across fitting, selection and evaluation data. [Lean proof](CopyAttribution.lean) · [Axiom audit](copy-attribution-lean.txt)

| Reader | All-token perplexity | Copy-hit perplexity | Copy-miss perplexity |
| --- | ---: | ---: | ---: |
| Native decoder | 35.671 | 12.707 | 433.200 |
| Stock copy mixture | 27.253 | 8.028 | 524.042 |
| Conserving constant | 28.483 | 9.245 | 433.200 |
| Conserving shuffled | 28.283 | 9.153 | 433.200 |
| Conserving learned | 27.827 | 8.946 | 433.200 |
| Conserving oracle | 26.092 | 8.167 | 433.200 |

Fit on 128 hosts, select strength on 64 different hosts, and score 64 evaluation hosts. Uncertainty resamples evaluation hosts with the three seeds paired. The unconstrained five-feature blend selected a strength of zero under the same grid and miss-loss selection rule in all three seeds, so it coincides with native in the table. Stock copy retains better aggregate likelihood by **20.872 [15.343, 26.450]** millinats per target and raises miss loss by **190.372**. The oracle chooses an endpoint using the target and gives a reference for remaining headroom. The prespecified opened-data gate passes. [Decision](MASS_CONSERVE_RESULTS.json)

The first GPU submission failed before scoring because an archived helper module was missing. All three frozen fits completed after the helper was included in HPG array **55257979**. This stage verifies the frozen receiver. Decoder weight changes during pretraining can still change native probabilities.

## Independent APNIC transfer

Freeze every coefficient and strength before the first APNIC model score. The official archive supplies 53 articles on 44 distinct publication dates and 68,510 next-token targets per seed. The source audit rejects 20 candidate windows for exact overlap against the 36 historical roles, including Dallas, Cleveland and CERN. No APNIC domain rows were found in the historical fitting roles. [APNIC Blog](https://blog.apnic.net/)

| Reader | All-token perplexity | Copy-hit perplexity | Copy-miss perplexity |
| --- | ---: | ---: | ---: |
| Native decoder | 40.209 | 14.920 | 415.117 |
| Stock copy mixture | 28.947 | 8.623 | 501.282 |
| Conserving constant | 30.342 | 9.990 | 415.117 |
| Conserving shuffled | 30.150 | 9.900 | 415.117 |
| Conserving learned | 29.759 | 9.718 | 415.117 |
| Conserving oracle | 27.876 | 8.853 | 415.117 |

The frozen conserving receiver gains **300.933 [266.306, 337.090]** millinats per target over native, **19.378 [17.508, 21.209]** over the constant conserving blend, and **13.031 [11.506, 14.555]** over shuffled features. All seed effects are positive. The full-vocabulary check validates **384,838,563** exact complement entries. Stock copy has lower overall perplexity and raises copy-miss loss by **188.610** millinats per target. All three APNIC tasks in HPG **55259088** finish without Bala GPU reservations. Publication dates are the resampling unit. [Held results](APNIC_MASS_CONSERVE_RESULTS.json)

A differentiable dense reference verifies a second consequence of complement preservation. A miss receives the same native-logit gradient as the base loss and zero gradient along the copy and gate branches. Hit gradients can reach both branches. This is a synthetic autograd fixture with fixed support. A separately trained native decoder may still change complement predictions. [Gradient fixture](conserving_receiver.py) · [Fixture receipt](conserving-reader-gradient-check.json)

## Training the receiver and decoder

When both components learn from the conserving loss, changed gradients on copy hits raise later miss loss through the shared decoder. A one-step geometric test predicts the increase, and separate gradients preserve the native-only decoder trajectory exactly. The gain over an already fitted geometry head is small on the opened training monitor. [Gradient geometry and matched experiments](DECODER_GRADIENT_GEOMETRY.md)

## Learning scores for individual candidates

An 80-parameter score residual reduces APNIC perplexity from 29.759 to 28.697 while holding its support mass and miss probabilities fixed. The matched rotation and feature-group comparisons attribute the practical gain to existing probabilities and lexical metadata on the opened panels. [Candidate geometry and matched controls](CANDIDATE_GEOMETRY.md)
