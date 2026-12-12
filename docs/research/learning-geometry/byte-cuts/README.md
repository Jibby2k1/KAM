# Which encoding wins depends on where the prefix ends

**At random byte offsets, averaging two views of the same text beat either view alone. At a token-defined boundary, the separate-space view won.** The effect was much larger than the differences between dot and radial attention. Neither architecture won consistently across sources.

![Average next-byte losses at two types of text boundary](cuts.png)

Compare the three colors vertically at each type of boundary. The left and right endpoints predict different bytes. The two models overlap closely. These results concern a single next byte per window. They do not measure whole-document perplexity or an improvement in ordinary pretraining.

## One text, two forecasts

A small language model sees either a separate space token (S) or an encoding that moves a suffix of the preceding word onto the space token (M). For instance, the pair [an][space] can become [a][n space]. Both encodings use the same vocabulary and token count. [Encoding details](../space-attachment/README.md).

We trained on 16,384 FineWeb-Edu windows, each shown once. A fixed permutation assigned half the windows to each encoding. At evaluation we supplied the prefix in both forms and summed each token distribution by first byte. The arithmetic pool gives each byte the mean of its two probabilities. This uses one model and **two forward passes**. Separate specialists were trained on all S or all M with the same text, initialization and order.

## What changed across the experiments?

1. On 235,676 selected within-window positions with four common preceding input IDs, a normalized geometric byte pool beat S, M and the arithmetic pool. It failed against pooling token probabilities geometrically before converting to bytes on arXiv. This diagnostic uses previously tokenized text.
2. We then scored the first byte after each original 65-token prefix. Each prefix was encoded independently of its suffix. The geometric pool lost to S and the arithmetic pool on every source and seed. Arithmetic also lost to S.
3. At exactly 96 bytes, the geometric pool saved 0.294–0.324 nats against S, clearing a narrower diagnostic threshold. Arithmetic had the lowest loss among the mixed-model views. This observation motivated a separate offset test.
4. Before scoring, we fixed one random prefix length from 64 through 128 bytes inclusive for each of the same windows. We tested the arithmetic pool against six controls. The offsets were new. **The texts had been examined before.**

At the original boundary 35.6–36.2% of targets were ASCII spaces, compared with 16.0–18.2% at byte 96. A decomposition averaging both replacement orders assigned about 35–41% of the geometric pool’s swing against S to the frequency change. Most of the change was within the space and non-space groups. These are descriptive comparisons. Prefix length, content and the target also change.

## Randomized offsets

The table gives average next-byte negative log loss in nats and pooled top-one accuracy. Each source has 3,072 windows in 768 host or paper groups. The final column shows savings against M, the lower-loss single view at these offsets, with simultaneous paired intervals. Lower loss is better.

| Source | Head | S | M | Arithmetic | Accuracy | Savings vs M |
|---|---|---:|---:|---:|---:|---:|
| C4 | Dot | 3.1670 | 2.8747 | 2.7661 | 28.96% | .1086 [.0628, .1557] |
| C4 | Radial | 3.1689 | 2.8719 | 2.7626 | 28.97% | .1093 [.0632, .1565] |
| arXiv | Dot | 3.4442 | 3.0902 | 3.0047 | 27.04% | .0856 [.0430, .1301] |
| arXiv | Radial | 3.4421 | 3.0945 | 3.0049 | 27.01% | .0896 [.0459, .1349] |
| PubMed | Dot | 3.2720 | 2.9533 | 2.8553 | 27.76% | .0980 [.0524, .1474] |
| PubMed | Radial | 3.2702 | 2.9588 | 2.8560 | 27.87% | .1028 [.0565, .1490] |

Arithmetic beat both views, both geometric alternatives and both single specialists in every paired start. All 36 adjusted lower limits exceeded .001 nats and every contrast passed the required eight of nine positive signs. Mean gains against both single views held in each of the four prespecified length bands. Against the arithmetic ensemble of two specialists, mean absolute differences in aggregate loss were below .002 nats in each cell and all intervals included zero. That comparison does not establish equivalence.

## What averaging guarantees

For normalized geometric pooling, let a and b be the two log probabilities of the correct byte. Let D be minus the log of the sum of square roots of the products of corresponding probabilities. The pooled log probability is (a+b)/2+D. Since D ≥ 0, pooling saves D against the average of the individual losses. It beats both forecasts on the observation exactly when |a−b| < 2D. Thus a weaker second view can hurt.

For arithmetic pooling, the correct probability lies between the two forecasts on each observation. It can nevertheless win on average if the stronger view changes across examples. [Lean](Pool.lean) verifies the geometric score algebra, affinity identity and sign under the stated assumptions. [Five-statement audit](Pool.audit). The neural experiments are empirical.

## Checks and scope

Both heads use a 635,742-parameter two-block decoder. Radial subtracts a fixed key norm penalty. Nine starts 12001–12009 share minibatch order 8711 and the 50/50 assignment 71429. Training uses 512 AdamW updates of 32 rows. The paired intervals condition on these fits. We used PCG64 14110 for the randomized cuts in C4, arXiv, PubMed order and 14111 for 12,000 shared resamples per source with tails .025/36. Length bands were 64–79, 80–95, 96–111 and 112–128 bytes. We verified prefix reconstruction, the same mixed and specialist weight hashes at three checkpoints, all original-boundary group losses to absolute tolerance 10⁻¹⁰ and original-boundary correct counts exactly. These experiments used HPG L4 arrays 55383020, 55383405, 55383829 and 55384372. Later jobs replayed fits to change the scoring position. They do not constitute additional independent seeds.

[Selected positions](positions.json) · [Token boundary](seam.json) · [Fixed byte](fixed.json) · [Random byte](summary.json) · [Random-offset evaluation](seam.py) · [Prefix builder](prepare.py). The study scripts expect private tapes. Run `python verify.py` and `python visual.py` in this directory to check the exported summaries and regenerate the chart. Savings in JSON are in millinats, and the reference method varies by experiment.
