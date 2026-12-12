# Where does a training sample change predictions?

[Double-quote training intervention](../quote/README.md)

**On seven of eight evaluation panels, switching the news sample moved average loss more than switching the attention rule.** This compares the smaller absolute news effect across the two models against the larger absolute architecture effect across the two samples. PubMed is the exception. The two models preferred the same sample on each panel. We could not reliably distinguish their sensitivity to this change on any panel.

![Effects of the training sample and attention rule](source.png)

## The punctuation clue

On Python standard-library prefixes, radial trained with sample B cost 197.18 extra millinats per target relative to A. About 158 came from a single token, the standalone ASCII double quote. On NumPy that token contributed 145.8 out of 153.62. In the news training labels it appeared 10,434 times in A and only 59 times in B. The medical component was identical. With dot attention the same token contributed 128.7 and 119.9 on the two panels. Individual contributions can exceed the net gap because other tokens favor B.

This is an exploratory loss decomposition. Add the difference in negative log probability at each occurrence, then divide by **all** targets. It identifies where the loss appears. Only a training intervention can establish what caused it. The code panels contain many docstrings, and the absolute perplexities are high. A smoothed unigram predictor outperformed both models on NumPy in both samples.

## Matched next-token comparison

Each row uses the same documents across the four models. Lower perplexity is better. A and B identify the news portion of training. Each model also saw the same PubMed A text.

| Panel | Openings | A dot | A radial | B dot | B radial | Unigram A / B |
|---|---:|---:|---:|---:|---:|---:|
| Python standard library | 234 | 972.85 | 915.21 | 1133.42 | 1114.69 | 933.11 / 1096.04 |
| NumPy | 48 | 1119.21 | 1041.97 | 1241.68 | 1214.98 | 992.80 / 1155.24 |
| XSum | 2,048 | 214.30 | 209.57 | 191.63 | 190.59 | 1059.32 / 1094.24 |
| BillSum | 1,522 | 180.03 | 180.56 | 292.20 | 306.29 | 627.17 / 801.31 |
| arXiv | 2,048 | 203.52 | 201.98 | 187.97 | 186.89 | 937.62 / 900.53 |
| C4 | 2,048 | 309.09 | 305.11 | 273.24 | 270.99 | 1188.43 / 1156.27 |
| News | 4,096 | 155.05 | 150.47 | 96.21 | 95.75 | 868.38 / 801.02 |
| PubMed | 4,096 | 63.83 | 62.75 | 64.05 | 63.19 | 729.97 / 721.23 |

Radial passed against dot on news and PubMed for both samples, and on XSum, arXiv and C4 for B. Dot passed against radial on BillSum for B. Neither code comparison passed under either sample. A significant effect in one sample and an unresolved effect in the other do not establish an interaction.

## What changed in training?

We used 16,384 news and 16,384 medical prefixes per model, 150 labels each, a shared byte vocabulary, 1.71M parameters, two orders and nine paired starts. The news samples are taken from different CNN/DailyMail shards. The news evaluation panel is disjoint but drawn from the same shard as B. Each headline comparison uses the exponential of average loss over 18 fits per arm. The unigram uses add-half smoothing on training targets only. It has no access to previous tokens.

The [earlier mixed experiment](../online/README.md) switched both training samples. The [source crossing](../crossed/README.md) identified a news effect on a frozen first-layer intervention. Here we change the training sample and compare the intact networks. All eight panels were already opened. These findings apply to these samples, tasks and model size. They do not show that data always dominates architecture.

## Reproduction

The [protocol](PLAN.md) covers five paired contrasts per panel and separate document or package and initialization bounds. Each contrast requires both orders, at least eight starts, a magnitude above one millinat and intervals excluding zero on both axes. No interaction passed. This does not establish equality. The extreme bootstrap tails have limited resolution with nine starts. The main code-panel result was motivated by prior radial scores.

The 18 L4 tasks used 1,037 GPU seconds. All 216 prior radial hashes, 36 radial training traces and both code-panel losses reproduced. An independent calculation from document scores reproduced all 40 means and 160 interval endpoints.

Run `python analyze.py` then `python chart.py` with NumPy and Matplotlib. The eight panel files contain mean loss by sample, start, order, architecture and whitespace transition, anonymous group sums, group sizes, frequency contributions and unigram scores. Frequency bins use log ratios of smoothed training frequencies A over B with cuts at −log 2, zero and log 2. Contrast order is B minus A for dot and radial, their difference, then dot minus radial for A and B. [Training](scale.py), [extraction](extract.py), [token analysis](tokens.py) and [independent audit](verify.py) require original private inputs or run outputs.
