# Which weights need to move?

**Restricting feedforward learning weakened the timing preference more than restricting attention in every paired start. Even so, 88–89% of the original preference gap remained.** There is a difference between finding a behavior in trained weights and showing that the model cannot learn it another way.

![Change in preference and prediction quality under matched freezing](freeze.png)

## What we froze

Start two small language models at the same weights. One learns to mix adjacent fragments immediately when a spelling rule fires (C). The other waits one position (D). In each model, we froze either the query, key, value and output matrices of both attention layers, or the incoming and outgoing weights for half the hidden channels of both feedforward layers. The latter comparison averages a run freezing even channels and another freezing odd channels. In both cases the restriction touches exactly 294,912 weights. Embeddings, biases, normalization, positions and vocabulary projection still learn. Frozen matrices participate in the forward pass, gradient calculation and clipping. We restore them after each optimizer update, including weight decay.

At evaluation, compare delayed with immediate mixing at the present position, averaging equally over both histories. This loss difference is the model’s preference. Subtract the D-trained model’s preference from the C-trained model’s preference to get the gap G. It includes the entire model. This differs from isolating a reader while holding its embedding table fixed.

## What changed

| Decoder and source | Full G | Freeze attention G | Freeze half feedforward G | Attention minus feedforward, simultaneous interval |
|---|---:|---:|---:|---:|
| Dot · XSum | 0.6115 | 0.6384 | 0.5362 | +0.1022 [0.0945, 0.1095] |
| Dot · arXiv | 0.5352 | 0.5520 | 0.4774 | +0.0747 [0.0653, 0.0841] |
| Radial · XSum | 0.6166 | 0.6377 | 0.5439 | +0.0938 [0.0875, 0.0995] |
| Radial · arXiv | 0.5395 | 0.5505 | 0.4752 | +0.0752 [0.0653, 0.0878] |

Units are nats per target. Full minus restricted feedforward was also positive in every paired start. All eight adjusted lower bounds exceeded zero. The [protocol](PLAN.md) uses 100,000 paired draws over nine starts and 64 contiguous blocks of eight rows with a two-sided Bonferroni adjustment. Both architectures use the same training and evaluation panels. They do not count as independent replications on new sources.

### Does a stronger preference predict a better language model?

Here each model reads its usual input, with immediate mixing throughout. Lower perplexity is better. The two complementary restrictions are averaged in log loss before exponentiation.

| Decoder and source | Full PPL | Freeze attention PPL | Freeze half feedforward PPL |
|---|---:|---:|---:|
| Dot · XSum | 165.24 | 160.47 | 192.66 |
| Dot · arXiv | 167.36 | 171.05 | 190.33 |
| Radial · XSum | 161.09 | 158.87 | 189.58 |
| Radial · arXiv | 166.92 | 170.75 | 189.72 |

Freezing attention increased the preference gap on both sources, yet the ordinary loss moved in opposite directions. Restricting feedforward learning consistently hurt ordinary predictions. It could reduce general modeling capacity as well as timing adaptation. Matching the number of fixed entries does not equate the functions that remain trainable. Neither intervention removes a component from the computation. The ordinary scores are descriptive.

These results complement the [post-training swaps](../piece-credit/README.md). Changing weights during training allows other components to compensate. High credit on an interpolation path does not imply a proportionate drop when limiting updates from initialization.

## Evidence

All fits used a single pass over 4,915,200 training targets and the first 512 previously examined windows from each of XSum and arXiv (76,800 targets each). Across 18 matched decoder and seed pairs, 144 models completed. All 36 original reference traces and 18,432 held block sums matched exactly. We independently recomputed every ordinary metric and all eight bootstrap intervals. The five HPG tasks took 1,860 L4 seconds combined. [Scores and accuracy](scores.csv) · [Intervals](intervals.csv) · [Checks](verification.log).

Run `python3 verify_summary.py` here for a check of the aggregate arithmetic. The training and full audit scripts document the original procedure and depend on private inputs and traces.

## A different intervention

Can a small learned vector that explicitly signals mixing improve ordinary prediction? See [the indicator comparison](flag/REPORT.md) and [removal test](history/REPORT.md). They score all 2,048 windows per source and use different denominators from the 512-window experiment above.
