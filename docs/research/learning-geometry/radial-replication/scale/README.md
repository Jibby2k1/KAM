# A radial score changes how keys learn

[Fresh articles and gradient reassignment](../recipient/README.md)

**At width 192 the radial model lowered perplexity by 1.55% on news and 2.20% on PubMed compared with dot attention.** It won all nine paired starts on each source. A model using the same radial scores but blocking backpropagation through the squared key length also lost to full radial in every start. This supports a role for the training gradient in these small decoders.

![Paired learning curves](scale.png)

## Held-out next-token prediction

Each model saw 4,915,200 targets. Perplexity is exp(mean loss in nats per token), pooling the nine starts. Lower is better. Width 192 at 1,024 updates was the primary endpoint. The first two rows are descriptive.

| Width | Source | Dot | Full radial | Detached cost | Sharpened dot |
|---|---|---:|---:|---:|---:|
| 96 | News | 121.82 | **121.00** | 121.53 | 121.95 |
| 96 | PubMed | 71.17 | **70.65** | 71.83 | 70.94 |
| 192 | News | 91.54 | **90.11** | 91.33 | 91.85 |
| 192 | PubMed | 52.18 | **51.04** | 52.89 | 51.88 |

The wider model had a larger advantage at the final checkpoint in these two runs. The learning curves differ by source. On news, the wider model's lead was larger at 512 updates than at 1,024. On PubMed it continued to grow slightly. Two widths and two text streams cannot establish a scaling law.

## How much did each control lose?

The entries below are control loss minus full radial loss at width 192 after 1,024 updates, in **millinats per token**. Positive favors radial.

| Source | Control | Mean | Lower bound over articles | Lower bound over starts | Starts favoring radial |
|---|---|---:|---:|---:|---:|
| News | Dot | 15.67 | 14.95 | 10.13 | 9/9 |
| News | Sharpened dot | 19.12 | 18.37 | 9.37 | 8/9 |
| News | Detached cost | 13.40 | 12.80 | 7.08 | 9/9 |
| PubMed | Dot | 22.20 | 21.59 | 17.17 | 9/9 |
| PubMed | Sharpened dot | 16.26 | 15.65 | 11.00 | 9/9 |
| PubMed | Detached cost | 35.67 | 34.86 | 32.25 | 9/9 |

All six comparisons passed the frozen checks. We required at least one millinat per token of mean improvement, at least eight positive starts and two positive adjusted lower limits. The two one-sided bootstraps resample 64 contiguous blocks of 64 articles with starts fixed, or nine paired starts with articles fixed. Each uses 20,000 draws and .05/12 lower tails. These are conditional checks, not a joint population interval. All 144 earlier narrow-model checkpoint records replayed exactly through step 512.

![Removing only the key cost gradient](backward.png)

Blocking the gradient left a slight advantage over dot on news but a worse result on PubMed. The change relative to full radial cannot be read as a percentage of the dot-to-radial gap explained. The models follow different training trajectories. Sharpening dot by one fixed factor also failed to match radial. A tuned temperature family was not tested.

### Compute

We ran 36 single-L4 tasks with four fits per task, totaling 1,777 allocated GPU seconds including evaluation and overhead. Median synchronized training times in seconds, excluding held scoring and diagnostics, were as follows. Model order rotated by start. These timings describe this hardware and small batch regime only.

| Width | Source | Dot | Full radial | Detached cost | Sharpened dot |
|---|---|---:|---:|---:|---:|
| 96 | News | 5.96 | 6.10 | 6.07 | 6.04 |
| 96 | PubMed | 5.92 | 6.09 | 6.04 | 6.01 |
| 192 | News | 10.17 | 10.22 | 10.21 | 10.20 |
| 192 | PubMed | 10.16 | 10.35 | 10.22 | 10.20 |

## Which layer benefits from the gradient?

**Our layer-two hypothesis failed.** In the original comparison, the second layer's attention became much more diffuse with the gradient enabled. We predicted that restoring this gradient in layer two would improve predictions more. With the first layer alone restored, the models instead achieved lower mean loss on both sources.

![Loss saved and changes in attention entropy during training](layers.png)

This follow-up reused the opened panels. Each row gives held perplexity and, on 32 fixed training prefixes, average layer-two attention entropy in nats and the within-head standard deviation of key lengths. All four models compute radial scores in both layers. Only the indicated layers differentiate through the squared length.

| Gradients enabled | News PPL | Entropy | Length SD | PubMed PPL | Entropy | Length SD |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 91.33 | 2.16 | 3.08 | 52.89 | 2.04 | 2.26 |
| First only | 90.16 | 2.19 | 3.70 | 51.46 | 2.17 | 2.02 |
| Second only | 90.97 | 3.03 | 1.10 | 52.15 | 2.90 | 1.18 |
| Both | 90.11 | 3.01 | 1.10 | 51.04 | 2.81 | 1.30 |

Let A, B, C and D denote mean log losses in table order. Average over the two orders of restoring gradients. The first layer saves ((A−B)+(C−D))/2 and the second saves ((A−C)+(B−D))/2. Their sum is A−D and the second minus the first is B−C. The interaction A−B−C+D is positive when the individual savings overlap.

| Millinats per token | First | Second | Interaction | Second minus first | Lower limit over articles / starts | Starts favoring second |
|---|---:|---:|---:|---:|---:|---:|
| News | 11.18 | 2.23 | 3.52 | −8.95 | −9.54 / −14.74 | 2/9 |
| PubMed | 24.53 | 11.14 | 5.94 | −13.39 | −13.91 / −18.65 | 0/9 |

The directional rule required at least eight starts per source and both conditional lower limits above zero (.05/4 tails). The opposite direction is descriptive. On news, restoring only the first gradient cut perplexity by 1.17 while layer-two entropy moved just 0.03 nats. The more visible change in entropy was a poor guide to which intervention helped more. This experiment does not isolate entropy as a cause.

The 18 follow-up L4 tasks used 1,080 GPU seconds for 72 fits including 36 repeated controls. All 216 repeated checkpoint hashes and the controls' training losses, gradient norms, diagnostics and held losses matched exactly.

[Follow-up protocol](layer-plan.md) · [Training](layer_training.py) · [Aggregate arrays](layers.npz) · [Analysis](layers.py) · [Plot](layer_plot.py)

Run `python layers.py` and `python layer_plot.py` in this directory. The loss tensor x indexes source, start, table row, checkpoint and article block.

## What is different about the gradient?

A dot score is q·k. The radial score subtracts ‖k‖²/2 before the common division by the square root of head dimension. Detaching the cost keeps its numerical value at every forward evaluation but treats it as constant during backpropagation. At identical weights, the local key derivative before scaling is q − k with the live cost and q with the detached cost. For a key seen by many queries, the difference in its loss gradient is −k times the sum of the incident logit gradients divided by the square root of head dimension. This is a signed, data-dependent signal. It need not shorten every key.

[Lean statements](backward.lean) · [Axiom audit](backward.audit) · [Autodiff fixture](gradient.py)

The algebra verifies the exact scalar finite changes, including the quadratic remainder. The autodiff check verifies the local identity on synthetic masked attention. Initial radial and detached logits matched exactly. Different gradients can then produce different weights and predictions. This comparison measures the effect of removing the gradient throughout training, including downstream adaptations.

### Why use a temperature control?

With independent centered Gaussian coordinates of equal variance s, a query-key product has variance s². Half the squared key coordinate has variance s²/2, and their covariance is zero. The combined score variance is therefore 1.5 times that of the dot product. Multiplying the dot logit by √1.5 supplies a simple reference. These assumptions need not hold for learned keys. The formal variance calculation takes the moment identities as hypotheses.

A global temperature cannot match every radial ranking margin at fixed features. Negating the query reverses the dot margin exactly. Averaging the two radial margins instead leaves the difference between the two squared-key costs. This difference vanishes for equal-length keys. This statement does not constrain how a trained network might re-encode its features.

## Design and limits

Each two-layer decoder uses three heads, 2,046 token types and 151-token article prefixes. Width 96 has 635,742 parameters. Width 192 has 1,711,806. One training stream per source is shared across starts and arms. Each stream contains 32,768 prefixes, with 150 prediction targets per prefix. At 512 updates the learning rate reaches .0002, then decays to .00002 over another 512 updates. Both widths share this schedule and the prior AdamW settings. Width changes head dimension and parameter count together. Continuing changes both data exposure and learning rate.

The first half reused the [previous training prefixes](../README.md). The continuation and evaluation used disjoint prefixes from [CNN/DailyMail training shard 2](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0) and [PubMed training shard 2](https://huggingface.co/datasets/ccdv/pubmed-summarization/tree/6b30a2cae59b11ed77cb19959bffccbbd18e1106/document). The screen excluded prior article hashes and shared 32-token runs in screened prefixes. Near duplicates remain possible. These are custom held panels within each training source. Each panel has 4,096 articles, or 614,400 target tokens shared across starts. Earlier checkpoint losses in this study use the new panels, so they need not equal the previously published losses.

[Study protocol](PLAN.md) · [Training](scale.py) · [Decoder](decoder.py) · [Aggregate data](summary.npz) · [Checks](estimate.py) · [Figures](chart.py)

Run `python estimate.py` with NumPy and `python chart.py` with Matplotlib beside the aggregate data. Loss axes are width, source, start, arm (dot, radial, detached, sharpened dot), checkpoint and contiguous article block. Checkpoints are 128, 256, 512, 768 and 1,024. Diagnostic traces also include initialization. They record mean and spread of key norms and average attention entropy for each layer and head on 32 fixed training prefixes. The scripts for training require the screened tensors and CUDA environment. The archive contains no article text.
