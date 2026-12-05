# What four small models learn from TinyStories

The GRU had substantially lower next-byte loss than widened dot and both KAM arms at this size and exposure. Applying a norm-preserving SiLU feature map to both KAM score inputs barely changed held loss. Turning off either fitted KAM bank also had a small effect. The GRU depended strongly on immediately preceding bytes, and its response to an unrelated prefix fell much faster than the attention models' response.

![Loss, activation geometry and prefix-swap response in matched TinyStories pretraining](../../../docs/demo/media/tiny-pretraining-score-maps.png)

## Held prediction

The historical test uses 1,024 complete TinyStories story spans, one 129-byte window per story. Each model fits 4,194,304 next-byte targets from scratch per seed. All four models within a seed see the same training bytes and order. Three paired seeds use a fixed optimizer and the checkpoint at update 1,024. Validation uses 512 different stories. The data census finds zero exact normalized matches across the archive split roles. Near duplicates and transfer to a second source remain unmeasured in this comparison.

| Model | Trainable parameters | Held NLL (nats/byte) ↓ | Bits/byte ↓ | Byte perplexity ↓ |
| --- | ---: | ---: | ---: | ---: |
| Widened dot | 43,852 | 2.21943 | 3.2020 | 9.2021 |
| Identity KAM | 43,810 | 2.22885 | 3.2156 | 9.2892 |
| Norm-preserving SiLU KAM | 43,810 | 2.22901 | 3.2158 | 9.2906 |
| GRU | 43,456 | 1.44386 | 2.0831 | 4.2370 |

The primary paired contrast, SiLU minus identity KAM, is **+0.000154 nats/byte [−0.000435, +0.000743]**. The paired GRU-minus-dot contrast is **−0.77557 [−0.80192, −0.74922]**. Both KAM-minus-dot means are about +0.0095 nats/byte and both intervals cross zero. The intervals are paired Student intervals over three seeds with the sampled test stories held fixed. Byte perplexity exponentiates the mean NLL and uses bytes as the unit. Shared exposure and parameter counts define the comparison. The GRU has a 64-channel state, while the other models have 32-channel residual streams and learned additive position vectors.

## What the predictions depend on

Replace each story window's first 64 input bytes with an unrelated held story's prefix, then leave the remaining input and every scored target in place. Reconstructing each unchanged prefix gives an exact output sham. The table reports the KL divergence between the clean and swapped next-byte distributions averaged over each offset band. Offset zero is the first shared input/query byte after the replacement.

| Model | Offsets 0–15 | 16–31 | 32–47 | 48–63 |
| --- | ---: | ---: | ---: | ---: |
| Widened dot | 0.05966 | 0.02619 | 0.01607 | 0.01051 |
| Identity KAM | 0.05851 | 0.03000 | 0.01877 | 0.01329 |
| SiLU KAM | 0.05833 | 0.02994 | 0.01878 | 0.01330 |
| GRU | 0.24240 | 0.0001027 | 0.000000421 | 0.00000000296 |

The GRU loses **0.25945 nats/byte** in the first band under the swap, then **0.00020** in the second. Widened dot loses **0.01913** and **0.00783**, respectively. More persistent sensitivity can reflect the model continuing to use useful or misleading context. The swaps need not produce coherent stories, and the decay does not measure every form of long-term recall.

Setting the two learned bank gates to zero on the same fitted model raises NLL by **+0.00160 [−0.00194, +0.00514]** for identity KAM and **+0.00061 [−0.00024, +0.00147]** for SiLU KAM. The trained gate scales have absolute values between 0.156 and 0.337. The small endpoint effects therefore concern the whole learned write and reader together, rather than the scale being exactly zero. This intervention does not identify which examples use the memory bank.

## How the representation changes

For 512 fixed validation windows, pool final-normalization states at eight preset token positions. Let the centered activation matrix be \(H\). The covariance participation ratio \(\operatorname{tr}(H^\top H)^2/\|H^\top H\|_F^2\) measures how evenly variance is spread across directions. For the attention models it starts above 12, falls to about 4 at update 128, and returns to about 7. The GRU reaches 17 of its 64 available directions, compared with 7 of 32 in the attention models. Linear CKA uses corresponding validation rows and compares each model with its own final checkpoint. At 128 updates it averages 0.810 in GRU, 0.716 in dot and 0.722 in both KAMs. A final CKA of one is a self-comparison. The L4 measurements give observed training trajectories in this protocol. They provide neither convergence guarantees nor evidence of a topological loop.

The exact [two-key SiLU construction](../../../docs/research/SILU_SCORE_GEOMETRY.md) proves a score-map capability. This natural-text result finds no material benefit from adding that capability to this bank under the fixed training recipe. The most discriminating empirical observation is the GRU's better prediction paired with rapid loss of sensitivity to the replaced prefix.

## Reproduction

The [fixed protocol](PROTOCOL.md) specifies fit seeds, checkpoints and the held intervention. The [census code](source_audit.py) pins the file names and source hashes. The [model runner](run.py) uses the public archive's decoder and memory components. The [summarizer](summarize.py) regenerates the chart from aggregate [fit receipts](fits.safe.json) and [held receipts](held.safe.json). It prints the [paired summary](summary.safe.json). HPG CPU job 54303585 passed the synthetic fixture. Fit jobs 54303593_0–2 and held jobs 54303594_0–2 completed successfully under uf-dsi. The three fits finished before test access. Raw stories, checkpoint tensors and raw hidden states stayed on HPG.
