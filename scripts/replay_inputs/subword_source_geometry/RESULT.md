# From byte models to subword pretraining

The lexical cache improves held likelihood on all three source roles at the tested budget. Historical source context does not reproduce its earlier byte-model gain over the matched current-query context. A tied 11.43-million-parameter subword decoder trained from scratch supplies the test. The mean source-versus-query effect is negative on host-held web text, books and Federal Register. Seed-and-group sensitivity includes zero in all three cases.

## Ordinary next-token likelihood

All arms start from the same decoder weights within a seed. The native code scores three paired seeds and 2,097,152 target-token exposures, obtained by passing twice over 1,048,576 distinct labeled positions. Dense short and wide read up to 256 and 1,023 tokens, respectively. The three memory arms use the same short decoder and a frozen lexical inventory from a 1,024-token history. The contextual heads match exactly in parameter count. The same-exposure count comparator uses the identical distinct labeled positions.

| Final held corpus | Tokens / groups | Short dense | Long dense | Count | Affine cache | Query cache | Source cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu host-held | 131,072 / 795 | 2.18864 | 2.19338 | 2.14094 | 1.96780 | **1.96645** | 1.96821 |
| Books and essays | 98,304 / 8 | 2.52543 | 2.52660 | 2.54526 | 2.41553 | **2.41390** | 2.41707 |
| Federal Register | 98,304 / 8 | 2.32693 | 2.33416 | 2.34052 | 1.69995 | **1.69974** | 1.70056 |

The table uses bits per scored UTF-8 byte. The source model's final paired NLL saved over query is **−0.00559 [−0.00654, −0.00466]** on native text, **−0.00874 [−0.01060, −0.00699]** on books and **−0.00257 [−0.00359, −0.00161] nats/token** on regulatory text. These intervals pair groups and hold the three models fixed. The sensitivity intervals that resample both training seeds and groups span zero in every cohort. Native source perplexity is 517.86 versus 514.98 for the matched query model and 1,042.80 for short dense. The source arm misses the registered +0.002-nat rule at both designated budgets.

The optimizer loop averages 10.88 seconds for short dense, 13.46 for wide dense, 16.69 for affine cache, 19.03 for query and 21.33 for source on the same RTX PRO 6000 model. Exact realized optimizer, decoder-token and memory receipts are included. This is equal target exposure with different compute. Both contextual arms reach peak allocation about 1.34 GB in these runs.

![Subword likelihood by read policy, paired seed sensitivity, checkpoint weights and prefix projection](../../../docs/demo/media/subword-pilot.png)

## Causal localization and learning geometry

At fixed model weights, zeroing the source score costs only +0.000003, +0.000031 and −0.000013 nats/token on the three cohorts. By contrast, moving the same dose from correct distant values to wrong ones raises observed loss by 1.484 nats on 12,297 qualified native tokens. The sham moves the dose between wrong values, gives exactly zero change, and restoration error is at most 0.00000048 nats on the evaluated sets.

The crossed trained decoder/head estimates localize nearly all of the source model's loss relative to its matched query counterpart to the decoder and tied token embedding. On host-held web text the decoder main effect is −0.00558 nats/token and the head main effect is −0.00001. Mean effects add to the diagonal comparison. On external books the corresponding effects are −0.00868 and −0.00005, and on Federal Register −0.00263 and +0.00006. The two crossed cells use models with the same initial decoder and data order, and the inference swap can place a head outside its training joint configuration. [Crossed results](cross-result.json)

![Learning-age changes in effective dimension, correct-versus-rival cosine and matched-token neighbors](../../../docs/demo/media/subword-learning-geometry.png)

The effective dimension of the sampled source-prefix representation falls from 68–73 at initialization to 2.97–3.34 at the end. Correct-minus-rival cosine is positive early and negative late in all seeds. The learned cosine coefficient peaks near +0.20 at 256 steps and falls close to zero by 2,048. Matched-token nearest-neighbor agreement is already 66–67% at initialization, is 64–67% at the end, and is 64.9% using only raw prefix-token histograms. This baseline shows why apparent target grouping alone is inadequate evidence of learned specialization. The fixed sample has 256 target/rival pairs and 245 eligible same-emission neighbors distinct in host. Lean verifies that pooling orthonormal token vectors reproduces the raw histogram Gram matrix exactly. That idealized identity supplies an interpretation of the baseline, while the learned embeddings are measured separately. [Matched-count result](run/raw-geometry.json) · [Lean proof](HistogramGeometry.lean)

## Standard benchmark subsets

Each task uses 512 pinned examples and the same final checkpoints. Values are average percentages across seeds. HellaSwag and ARC-Easy report character-normalized continuation ranking. LAMBADA reports exact greedy final-word matching.

| Arm | LAMBADA exact | HellaSwag | ARC-Easy |
| --- | ---: | ---: | ---: |
| Short dense | 0.00 | 25.78 | 26.89 |
| Long dense | 0.00 | 24.41 | 26.30 |
| Affine cache | 10.48 | 26.04 | 27.47 |
| Query cache | 10.29 | 25.26 | 26.95 |
| Source cache | 10.22 | 25.52 | 26.37 |
| Random choice | — | 25.00 | 25.03 |

LAMBADA exact accuracy shows evidence of a cache benefit at this budget. The source-versus-query difference is unresolved on all reported metrics. The multiple-choice scores are close to random. The results concern these pinned subsets and zero-shot templates. They do not support a broad reasoning or coding claim. The token-aligned contamination scan covers available 32-token strings in the sampled items, has no exact hits against the training windows, and does not screen shorter or semantic overlap. ARC-Easy has 305 selected items without a 32-token string. [Benchmark rules and complete measures](bench/BENCHMARKS.md) · [Benchmark results](bench/result.json)

## Source and run fidelity

The FineWeb-Edu shard and tokenizer were verified by immutable digests. The host partitions are exact-host disjoint. The sample spans Common Crawl captures from 2013 to 2023. The audit screened 523,147 unique candidate target prefixes against 8,134,656 token-aligned train offsets and excluded four test and two validation windows. The independent model-transfer corpus uses sources outside that training acquisition and dated regulatory issues from 2025–2026. Its prefixes were checked against all three native partitions. The first preparation attempt stopped at schema validation because this release exposes a crawl snapshot field rather than an article date. The corpus download, split rule and held selection were retained.

The subword evaluations use the published checkpoint hashes plus a separate seal for each transfer and benchmark stage. All three likelihood, crossover and benchmark aggregates reproduced byte for byte. HPG receipts cover the RTX PRO 6000 runs and supporting CPU jobs, with no Bala GPUs. Raw training or benchmark text and weights are omitted from this result archive. [Corpus lock](SOURCE_LOCK.json) · [Native audit](tape/receipt.json) · [External audit](transfer_tape/receipt.json) · [Native likelihood and curves](result.json) · [Slurm receipts](hpg-receipts.txt)
