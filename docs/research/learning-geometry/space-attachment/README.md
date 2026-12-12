# Moving a token boundary changes what the first block learns

In the [earlier intervention](../block-reliance/README.md), the number of tokens changed by 71%. Could that explain the difference? We changed the way spaces attach to words while keeping the number of tokens in every window exactly fixed. The first block still changed substantially.

![Length-matched space intervention](../../../demo/space-attachment.png)

## One change to the input

Start with the restricted encoding S. Find an ASCII letter token of at least two letters followed by a standalone space token. Move the shortest possible nonempty suffix of letters onto the space, leaving two valid nonempty tokens in the same vocabulary. For example, if the vocabulary supports it, the pair `[an][ ]` becomes `[a][n ]`. Apply this within the prefix and target separately. Call this policy M. Text, window length, target count, position indices, vocabulary, batch order, initialization, updates and scoring boundaries stayed fixed. The rule changed 413,491 training pairs, removing 57.8% of standalone space tokens. Both policies have 2,462,995 training targets.

## What changed

Averaging over FineWeb-Edu, C4, arXiv and PubMed at update 512, the training × inference interaction fell from **167.40 to 42.83** millibits per target byte, a 74.4% decline. Block one contributed 126.67 to the decrease and block two offset 2.10. Every paired seed on each source showed the same direction for the total interaction and block one. The interaction measures the cost of switching attention rules on frozen weights. It does not measure accuracy improvement.

The prediction cost of reattaching spaces was **114.06 for dot and 118.31 for radial** in the same units. The extra 4.25 for radial is much smaller. Two of 12 comparisons reversed, both on seed 8713. No reliable architecture gain follows from this study.

| Source | Interaction decrease [95%] | Cost to dot | Cost to radial | Extra cost to radial |
|---|---:|---:|---:|---:|
| FineWeb-Edu | 131.74 [129.78, 133.72] | 111.43 | 117.70 | 6.27 |
| C4 | 130.05 [127.97, 132.16] | 116.02 | 121.93 | 5.92 |
| arXiv | 107.74 [105.07, 110.45] | 118.34 | 119.98 | 1.64 |
| PubMed | 128.72 [126.39, 131.03] | 110.46 | 113.64 | 3.19 |

Each previously examined source has 768 groups of four windows. Intervals resample paired groups 12,000 times, conditional on seeds 8711–8713. We used the two-block architecture, interventions and scoring of the linked study. Both models replayed their unmodified forward passes exactly. The query-constant null changed no window by more than 0.000025 nats. The primary interaction and first-block tests passed. The prediction test required a positive lower bound and positive signs in every seed and panel. It failed.

## Why the interpretation is narrow

The standalone space fell from 28.84% to 12.05% of training targets. Empirical one-token entropy rose from 6.69 to 7.39 bits per token. This is a marginal statistic. It does not measure the entropy rate of the underlying text. A bigram reader trained on the same rows also needed 0.124–0.149 more bits per byte under M. It used a half-count unigram prior and ten unigram pseudocounts per predecessor. No attention mechanism was needed to see a prediction cost.

Equal length rules out token count alone as the explanation for this contrast. Frequency, local predictability, vocabulary usage and alignment all changed together. Scores measure the cost of the prescribed token sequence, with a known prefix boundary. This is an opened-data mechanism test, with no independent confirmation or causal attribution to entropy alone.

[Aggregate effects](effects.json) · [Token coverage](coverage.json) · [Count control](entropy.json) · [Checks](check.py)
