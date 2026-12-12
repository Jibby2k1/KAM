# When a fixed distance score beats a learned gate

[Follow-up at twice the width and training budget](scale/README.md)

**Fixed radial attention reduced held-out perplexity by 0.96% on news and 0.65% on PubMed.** These are matched training comparisons in small, two-layer language models. A more flexible signed penalty lost the earlier pilot. There is no evidence here of a general KAM advantage at scale.

![Learning curves and frozen edits](radial.png)

## Matched replication

| Source | Dot loss | Radial loss | Dot perplexity | Radial perplexity | Starts favoring radial |
|---|---:|---:|---:|---:|---:|
| CNN/DailyMail | 5.16673 | 5.15710 | 175.34 | 173.66 | 8/9 |
| PubMed | 4.31010 | 4.30356 | 74.45 | 73.96 | 9/9 |

Loss is mean negative log likelihood in nats per target. Perplexity is the exponential of the pooled mean. Each model saw 2,457,600 training targets in 512 updates. Each holdout had 4,096 screened articles and 614,400 targets, shared by all starts. The comparison controls for initialization, parameter count, text order, tokenization and update count. The radial term adds some arithmetic. Compute time was not matched.

The fixed score subtracts half the squared key length from the dot product before scaling. Both decoders use 635,742 parameters. They share the optimizer, but their initial predictions can differ. The result concerns the whole training recipe, including initialization effects.

| Dot minus radial loss | Mean | Lower bound over article blocks | Lower bound over starts |
|---|---:|---:|---:|
| News | .009628 | .009184 | .004741 |
| PubMed | .006538 | .006151 | .005099 |

Both sources passed the [locked criteria](PLAN.md). Within each source we separately resampled 64 contiguous blocks of 64 held articles with starts fixed and nine starts with articles fixed. We used 20,000 paired samples per check and one-sided .05/4 lower tails. Neither check is a joint population interval. The runs share one order per stream. The nine starts are paired within each source.

### What travels across sources?

Feeding the news-trained models PubMed text reduced perplexity from 633.84 to 622.60 for radial, with 8/9 starts favoring radial. In the opposite direction, PubMed-trained models scored 2229.88 for dot and 2229.40 for radial on news. Only 3/9 favored radial. The large absolute losses show severe distribution shift. These secondary comparisons do not support reliable transfer in both directions.

### Does the model still use the score?

Switching both layers of trained radial models to dot raised loss by .01612 nats on news and .06791 on PubMed. Switching trained dot models to radial also raised loss, by .00663 and .04394 respectively. All four effects were positive in every start. The trained weights depend on the scoring rule. In particular, simply changing the rule at inference did not reproduce the gains of training with it.

In PubMed radial models, switching the first layer alone cost .01465 and the second .03659. The combined cost exceeded their sum by .01667. This interaction concerns these specific edits. It does not identify a unique circuit or prove why training improved. Restoring the original scores reproduced the original article losses exactly.

## What the signed gate can express

With unscaled logits the fixed radial score is q·k − ‖k‖²/2. Completing the square gives −‖q−k‖²/2 plus a query-only offset. The offset cancels under softmax. We tested replacing the fixed coefficient with g(q) = tanh(w·q+b). This coefficient may change sign, so the result need not be a distance. A parameter-matched control replaces the squared cost by sum(k)/√6. For fixed q this control remains affine in k.

Take keys −u, 0 and u for unit u and a query perpendicular to u. The three logits are −g/2, 0, −g/2. With g positive the middle wins. With g negative it loses. Opposite queries along a perpendicular axis and a gate vector on that axis realize opposite signs. More generally the two endpoint scores minus twice the middle score equal −g even after adding any affine function of key position. No fixed coefficient can switch a strict middle peak into a strict valley on these same keys. [Lean](KeyCost.lean) checks the scalar identities and rank constraints [with standard axioms](KeyCost.audit). It assumes the signed values and fixed collinear keys. A trained network can change its keys and representations.

![Signed gate pilot](cost.png)

On a separate initial news comparison, the conditional models each added 198 parameters and started with exactly the dot scores. The signed cost finished at 5.29147 nats per token, versus 5.28782 dot, 5.28818 projection and 5.26326 fixed radial. It missed every registered comparison. Fixed radial beat dot in nine of nine starts here. That comparison was secondary and motivated the replication.

![Six gate trajectories](gates.png)

Freezing each signed gate at its mean on 512 training articles improved held loss by .00446 nats on average, with improvement in every start. Zeroing the gates improved the mean by only .00055 and helped four starts. The varying values hurt relative to the constant edit at fixed weights. This intervention does not measure retraining with constant gates. Head indices are initialization slots. No alignment of circuit identities across starts is assumed.

## Sources and replay

The [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0) pilot used training shard 1, with a screened panel from shard 2. Replication trained on shard 0 and evaluated on a separate panel from shard 2. [PubMed](https://huggingface.co/datasets/ccdv/pubmed-summarization/tree/6b30a2cae59b11ed77cb19959bffccbbd18e1106/document) used disjoint training and evaluation prefixes from shard 3. Training prefixes were reused from earlier diagnostics. The new panels excluded full article hash matches and shared 32-token runs against the screened news and PubMed prefixes and earlier evaluation windows. Near duplicates remain possible. We evaluated the first 151 tokens of each article, without highlights or abstracts as separate inputs. These are custom holdouts within training shards, not official benchmark splits.

Run `python analysis.py` in this folder with NumPy to reproduce the replication from [aggregate loss blocks](blocks.npz). Run `python radial_plot.py` with Matplotlib to plot the trajectories. The axes are source, start, training rule, evaluation and article block. Evaluations are native updates 128, 256 and 512, opposite source at 512, then toggling layer one, layer two and both. Each block is the average of 64 articles. Run `python pilot_check.py` for the [pilot summaries](summary.npz) and `python chart.py` for its figures.

[Replication training](confirm.py) · [Pilot protocol](pilot-plan.md) · [Pilot training](run.py) · [Shared score](train.py) · [Decoder](decoder.py). Training scripts expect the screened input tensors and a CUDA environment. No article text or checkpoints are included. The protocols are study records frozen locally before submission, published here after analysis.
