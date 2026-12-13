# Can the decoder predict rare events from its state?


A linear readout of the hidden state ranked rare events better on validation news. Against a simpler adjustment of the decoder’s own odds, it improved predictions on books and project reports but worsened them on software manuals and BillSum. Both architectures showed this split. The simpler adjustment beat a shared offset in 14 of 18 comparisons. Product features earned no confirmed wins over the linear state readout. Neither learned state readout passed the transfer rule.

![Held effects against matched controls](readout.png)

## A gain in prediction without a gain in ranking

The simpler method A learns a slope and an intercept on the decoder’s own rare-group log odds. In every one of the 18 fits, its effective slope was between 0.51 and 0.62 in the range where the correction was free to vary. Beyond the cap the slope returns to one. This transformation is strictly increasing. If the original model considered a rare event more likely at one position than another, the new model preserves that order.

![Fitted odds maps](odds.png)

Yet A won against the shared offset R on seven sources in both architectures, including the 512 external BillSum windows. It lost on Reuters, which contained no rare targets. Reviews was unresolved. The slopes are [measured parameters](slopes.csv). They show how a better probability scale alone can improve log loss.

## What did the hidden state add?

On validation news the mean area under the ROC curve across the 18 fits rose from 0.591 for the original odds to 0.814 for H, compared with 0.625 for the shuffled control. Validation also selected the penalty, so these numbers describe development behavior. On held books, H saved 4.07 bits per 1,000 bytes over A with dot attention. The adjusted interval was 2.62 to 5.70. On BillSum, H cost 8.04 bits per 1,000 bytes, with an adjusted interval for the cost of 4.08 to 12.30. All nine starts favored A on BillSum for each architecture.

The linear readout passed 9 of 16 transfer comparisons for dot and 8 of 16 for radial. Both hurt Reuters relative to R. Product features passed 3 of 8 and 2 of 8 respectively. Across all 18 source and model combinations, the product readout lost five comparisons with H and the other 13 were unresolved. This only tests one coordinate pairing. It cannot rule out nonlinear representations in general.

## Why the mean correction matters

The [derivation and Lean proof](context.md) split the gain into a source-wide change, alignment with errors within the source and a cost for moving probabilities. Our [post hoc accounting](attribution.csv) recovers the first term and the combined remainder from aggregate sums. It does not identify the other two terms separately.

For example, with dot attention on arXiv, the mean shift from R to H contributed −8.97 bits per 1,000 bytes and the remaining term contributed +4.25, yielding a loss of 4.71 up to rounding. On books the same decomposition gave +0.13 and +6.24, a net gain of 6.38. A useful signal inside the source can coexist with a costly change to its average prediction. This motivates measuring the two effects separately. It does not justify fitting an intercept on held labels.

A [batch-size correction](REPLAY.md) restored the original scoring convention after an early stop. The successful eight L4 jobs used 2,005 GPU seconds, following 456 seconds for the initial failed submissions. All 67 archived arrays per replay matched exactly. Recomputed baseline block scores differed by at most 9.3 × 10⁻⁹ in aggregate. All 144 decisions were independently reproduced.

## How the readouts generalize

Bits per scored byte on held windows and excerpts, averaged across nine starts. Lower is better. R is the shared scalar, A the recalibrated log odds, P the punctuation and token features, H the hidden state, D the sham, X the product features. The last columns give perplexity for R and H.

| Source | Model | R | A | P | H | D | X | R PPL | H PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 3.21638 | 3.21666 | 3.21765 | 3.21757 | 3.21790 | 3.21763 | 120.20 | 120.42 |
| Reuters | radial | 3.20586 | 3.20614 | 3.20717 | 3.20713 | 3.20746 | 3.20716 | 118.33 | 118.56 |
| Reviews | dot | 2.57500 | 2.57507 | 2.57470 | 2.57435 | 2.57454 | 2.57440 | 193.56 | 193.30 |
| Reviews | radial | 2.56083 | 2.56091 | 2.56052 | 2.56024 | 2.56041 | 2.56029 | 188.03 | 187.80 |
| XSum | dot | 2.47501 | 2.46777 | 2.47074 | 2.45791 | 2.46406 | 2.45859 | 133.22 | 128.79 |
| XSum | radial | 2.46462 | 2.45717 | 2.46007 | 2.44710 | 2.45368 | 2.44805 | 130.51 | 126.07 |
| arXiv | dot | 2.29683 | 2.28965 | 2.29088 | 2.30154 | 2.29946 | 2.30102 | 128.55 | 129.84 |
| arXiv | radial | 2.29758 | 2.29038 | 2.29177 | 2.30221 | 2.30024 | 2.30195 | 128.75 | 130.02 |
| C4 | dot | 2.60745 | 2.60274 | 2.59787 | 2.59900 | 2.60116 | 2.59983 | 204.95 | 201.45 |
| C4 | radial | 2.60057 | 2.59570 | 2.59075 | 2.59194 | 2.59428 | 2.59298 | 202.09 | 198.57 |
| Books | dot | 2.72766 | 2.72536 | 2.72163 | 2.72129 | 2.72417 | 2.72181 | 213.00 | 210.34 |
| Books | radial | 2.71836 | 2.71596 | 2.71216 | 2.71168 | 2.71459 | 2.71232 | 209.14 | 206.41 |
| Manuals | dot | 4.20431 | 4.18989 | 4.20478 | 4.19737 | 4.19061 | 4.19701 | 634.60 | 627.88 |
| Manuals | radial | 4.22016 | 4.20477 | 4.21967 | 4.21448 | 4.20783 | 4.21542 | 650.23 | 644.59 |
| Reports | dot | 2.14835 | 2.14724 | 2.14742 | 2.14630 | 2.14725 | 2.14645 | 122.77 | 122.21 |
| Reports | radial | 2.13874 | 2.13763 | 2.13782 | 2.13664 | 2.13767 | 2.13687 | 120.16 | 119.60 |
| BillSum | dot | 2.85375 | 2.84996 | 2.86609 | 2.85800 | 2.85358 | 2.85598 | 82.03 | 82.57 |
| BillSum | radial | 2.88635 | 2.88257 | 2.89888 | 2.89051 | 2.88629 | 2.88965 | 86.26 | 86.82 |

## Does the feature rank rare events within a source?

Development diagnostics before the final intercept adjustment. Area under the ROC curve measures how often an event receives a higher predicted probability than a non-event, counting ties as half. A constant score gives 0.5. Adding a constant to log odds cannot alter ranking. Interpret medical estimates cautiously because only three documents have positive examples.

| Model | Readout | News AUC | Medical AUC | News binary loss | Medical binary loss |
|---|---|---:|---:|---:|---:|
| dot | R | 0.590652 | 0.718682 | 0.031051 | 0.002179 |
| dot | A | 0.590652 | 0.718682 | 0.027993 | 0.002619 |
| dot | P | 0.716969 | 0.429456 | 0.026389 | 0.002344 |
| dot | H | 0.812787 | 0.787422 | 0.024262 | 0.001279 |
| dot | D | 0.626054 | 0.625369 | 0.027474 | 0.001591 |
| dot | X | 0.801956 | 0.790037 | 0.024564 | 0.001343 |
| radial | R | 0.592000 | 0.710574 | 0.031142 | 0.002216 |
| radial | A | 0.592000 | 0.710574 | 0.027987 | 0.002648 |
| radial | P | 0.718389 | 0.413201 | 0.026371 | 0.002366 |
| radial | H | 0.814721 | 0.746420 | 0.024228 | 0.001306 |
| radial | D | 0.624069 | 0.594888 | 0.027488 | 0.001616 |
| radial | X | 0.801422 | 0.802375 | 0.024583 | 0.001357 |

## One question per prediction

A decoder is about to predict the next token. Its input could be the end of a sentence, a symbol or a partial word. Can its internal state tell us when the answer belongs to a group it rarely saw during training?

We froze the 192-dimensional decoder and the temperature selected for it. The rare group contains 208 out of 2,046 vocabulary entries with fewer than ten appearances as targets in the first training pass. For each prediction let p be their total probability. We add one scalar to the rare logits, changing the log odds of p by that amount. The same shift applies to every rare token at that position. Relative probabilities within each group stay fixed. So each change in next-token loss is exactly the change in binary event loss.

| Code | Information used to choose the shift |
|---|---|
| B | No shift beyond temperature calibration |
| R | One constant per decoder |
| A | A constant and the decoder's own rare-group log odds |
| P | A plus visible token features, including punctuation, length, letters and exposure, for the current token and the mean over up to eight recent inputs |
| H | A plus the 192 final normalized hidden coordinates |
| D | Same inputs as H, trained with hidden vectors moved by one document within each development source, preserving positions and leaving the odds intact |
| X | A plus the first 96 coordinates and their products with the corresponding last 96 |

H is a linear projection onto one direction. X tests a particular pairing of coordinates. It can express interactions at the cost of losing direct access to half the coordinates. D supplies real hidden vectors at evaluation. P includes the current token's training frequency indicator. These are ablations of the information in the readout. They do not replace the internal attention layers.

## How we separated fitting, validation and calibration

We replayed [the count-supervised decoder](../format-transfer/README.md) with both attention geometries and nine paired starts. In pass one, 90% of the target was the recorded token and 10% came from a count table conditioned on the current token outside the document fold. Pass two used hard labels. Readouts were fitted only after update 2,048. The table was absent at evaluation.

Readout slopes start at zero. We minimized ridge-penalized binary cross-entropy using full-batch L-BFGS, selecting among three strengths on disjoint validation documents. We capped the contribution from standardized features at ±15 log-odds units at inference and calibrated the final intercept on a separate 1,024-document set. This equalizes predicted prevalence there. It need not equalize predictions on another source.

[Development counts](SPLIT.md) show an important imbalance. Of 1,434 rare training events for the readout, 1,418 appeared in news and just 16 in medical text. Validation has 699 and 19 respectively, with the latter confined to three documents. We therefore show area under the ROC curve within each development source as a diagnostic. Those validation scores participated in model selection. One cannot interpret the two domains as equally precise independent replications.

## How to read the evidence

Reuters, reviews, XSum, arXiv and C4 use the previous 150-target windows. Books, manuals and reports use the full native excerpts and rolling 150-token contexts of the transfer study. The external panel uses central windows from 512 BillSum title families, with [separate eligibility checks](EXTERNAL.md). All domains have appeared in some form in earlier research. These particular bills exclude the 1,522 previously scored openings and their title families. Family proxies cannot rule out every related document.

We used 180,000 paired bootstrap draws across nine starts and 32-document blocks. The numerator is total log loss saved and the denominator is total scored bytes times log 2. We recompute both on each resample. Intervals adjust for 144 two-sided comparisons. Passing requires a positive lower limit and at least eight positive starts. A loss uses the reverse criterion. Tests compare readouts within each decoder family. They do not assess superiority of one attention geometry over another.

[Design](PLAN.md) · [Validation](validation.csv) · [Ridge selection](selections.csv) · [Scores](scores.csv) · [Paired comparisons](tests.csv) · [Verification](independent.log). Full replay needs private inputs and earlier experiment receipts.
