# Can a model teach itself what it already knows?

[Try the training step](https://www.raulv.dev/KAM/teaching.html) · [Methods and checks](METHODS.md) · [37 Lean statements](proof/) · [Previous chapter](../error-neighbors/)

Suppose a memory suggests three possible next words. We can ask a tiny classifier to look at the reader's state and predict whether one of them will be right. If it succeeds, should we teach the reader to solve that extra task?

**The reader contained a useful clue. Following that clue during a training step failed to improve ordinary prediction reliably.** Here are the three tests that separate those claims.

## 1. Would the clue help on a token the classifier never saw?

We removed every occurrence of selected last-token identities from the extra classifier's training rows. The reader and memory kept their original knowledge of those tokens. We compared the classifier's edits with leaving the adaptive memory forecast alone.

| Inputs to the extra classifier | Web | Technical writing |
|---|---:|---:|
| 14 existing cues | −0.641 | −0.918 |
| Cues plus the trained token embedding | −2.588 | −3.493 |
| Cues plus the initial full state | −3.839 | −4.367 |
| Cues plus the trained full state | +1.191 | −0.356 |

Positive numbers are bits saved per 1,000 bytes of **all** text. The classifier used the same strength in every row. The trained full state beat the initial state in both families, with a borderline technical result sensitive to resampling noise. Its advantage over leaving the forecast alone remained uncertain in both. No comparison passed when we held out token pairs instead. [Predictions](blocked/means.csv) · [Adjusted intervals](blocked/decisions.csv) · [Tail sensitivity](blocked/tail_check.csv)

## 2. Where did the clue come from?

We gave the extra classifier a state computed from only the last two tokens. We could then switch the token table and the rest of the reader between their initial and trained versions. The reader making the original prediction stayed fixed.

![A two-by-two swap. Most of the Web improvement follows the layers that process the token vectors. Effective dimension falls with training.](swap.svg)

On Web text, keeping the initial embeddings and using trained layers saved **1.145** bits per 1,000 bytes after calibration. The reverse swap saved **0.018**. Replacing the layers with trained ones while keeping the trained table saved 1.658 [0.218, 3.149] on Web and 0.859 [−0.210, 1.825] on technical writing. Only the Web result passed. These hybrid models can have incompatible components.

The state also became more concentrated along a few directions. Its effective dimension fell from 36.6 to 23.6 out of 48. We rescaled those directions to bring the effective dimension back up to roughly 47. This had little observed effect on the score. The plots show how training changed the representation. The experiment leaves open whether that change caused useful predictions.

| Forecast | Web perplexity ↓ | Technical perplexity ↓ |
|---|---:|---:|
| Adaptive memory | 211.09 | 226.16 |
| Equal blend of two memory forecasts | 210.81 | 225.77 |
| Calibrated change using a one-token state | 210.40 | 225.76 |
| Calibrated change using a two-token state | 210.35 | 225.76 |

The two-token change saved 1.047 [−1.163, 3.467] and 0.033 [−1.444, 1.413] bits per 1,000 bytes over the blend. Neither cleared the rule. These panels were used in earlier studies. [Every comparison](parts/decisions.csv) · [Calibration](parts/dev.csv) · [Dimensions](parts/ranks.csv)

## 3. Does learning the extra task help ordinary training?

On separate groups of training passages we compared two steps of equal length. One reduced ordinary next-token loss. The other turned 5.71° toward the direction suggested by the classifier. We removed the classifier and memory before scoring the reader.

![The new direction adds a little, but the loss of ordinary progress is larger on average. All four measured intervals include zero.](gradient/gradient.svg)

The classifier improved on a lookup in all 48 measurements on the update inputs. Yet **zero of 12** comparisons passed on the diagnostic inputs. In the later dot reader, the extra direction contributed 2.46 micro-nats per byte at first order. Shortening the ordinary component cost 11.89. Finite-step effects cost another 3.60. The measured difference was −13.03 [−31.41, 5.01]. We found insufficient evidence to train with this rule. The interval allows benefit and harm. [Move the angle](https://www.raulv.dev/KAM/teaching.html) · [All controls](gradient/contrasts.csv)

## What information does the reader need?

[Erdoğmuş and Príncipe](https://pubmed.ncbi.nlm.nih.gov/18244501/) studied how the distribution of prediction errors can guide learning. Here the practical question is whether similar states call for similar corrections. In an [earlier test](../order/), two memories were equally concentrated and chose different examples. Their corrections differed sharply in usefulness.

A worked example from the first test makes this measurable. On technical text the trained full state pointed the right way by **4.077** bits per 1,000 bytes. Moving probability cost **4.433**. Thus the net was **−0.356**. The [proof](proof/) further divides that first term into differences between tokens and differences between contexts that end in the same token. A predictor can rely heavily on the first term and still struggle with the second. This is a finite-data log-loss identity. The experiments did not optimize Rényi entropy or estimate population mutual information.

**Conclusion.** A readable clue, a useful change to a prediction and a useful change to the model are three distinct results. We can measure the gaps between them. These experiments establish no general KAM advantage over dot attention and no improvement in pretraining.
