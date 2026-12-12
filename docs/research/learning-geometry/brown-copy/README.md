# Can a learned copy rule transfer to a different corpus?

The 97-parameter gate trained with a Web decoder improved ordinary prediction on the Brown corpus under both attention rules and both encodings. The hidden state supplied a smaller benefit beyond explicit features. Its incremental effect fell below our minimum size when the tokenizer could merge across spaces.

![Gate transfer versus incremental signal](../../../demo/brown-copy.png)

## What transferred

We used all 500 files across 15 categories of the [Brown corpus](https://www.nltk.org/book/ch02.html#brown-corpus), distributed by [NLTK](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/brown.zip). We removed part-of-speech tags and put one space between words. Four segments per file yielded 257,073 target bytes. This preprocessing makes spacing unusually regular. All retained rows passed checks for 32-token and 13-word matches against the screened tapes. The source was held out of model training and calibration. A discarded software check touched evaluation labels as described in the [run notes](log.md).

| Bits per byte, lower is better | Raw | Joint copy | Scalar | Explicit | State | Combined | Shifted state |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original dot | 2.81154 | 2.76086 | 2.77501 | 2.76816 | 2.76451 | 2.76541 | 2.76820 |
| Original radial | 2.79433 | 2.74602 | 2.75842 | 2.75172 | 2.74798 | 2.74896 | 2.75177 |
| Free merges dot | 2.75837 | 2.71375 | 2.72559 | 2.71460 | 2.71361 | 2.71404 | 2.71462 |
| Free merges radial | 2.75831 | 2.71378 | 2.72557 | 2.71458 | 2.71357 | 2.71402 | 2.71461 |

Raw and jointly trained models replayed the original [byte pointer](../byte-pointer/README.md) checkpoints. An exact match of the previous four bytes gives a local continuation vote. The joint model learns when to trust this vote. Its savings of 44.5–50.7 millibits per byte passed in all four settings. Leaving out any one category kept the estimated improvement positive.

A two-token Witten–Bell model with the explicit gate scored **2.31562** and **2.38819** bits per byte for original and free merges. Without copying it scored 2.34441 and 2.41723. Counts still led these small neural models.

## What did the hidden state add?

For a separate test we froze each raw decoder. We calibrated new gates on FineWeb-Edu and C4. The explicit gate sees classes of the last four bytes and the modal continuation, match count, recency, vote concentration, position and the model probability of the modal byte. The state gate sees 96 decoder coordinates. Combining both gives 192 inputs. The shifted control pairs the same features with states rotated by half the active positions in the same window (singletons stay fixed). It may see later states and is only an alignment diagnostic.

The combined gate saved 2.75–2.76 millibits over explicit clues with the original encoding and 0.56–0.57 with free merges. The latter effects were positive but missed the one-millibit threshold. The state-only gate scored slightly better than the combination in all four rows. Calibration and joint training have different data budgets.

We required positive gains in all three paired fits and an adjusted lower bound above 0.001 bit per byte. The joint test passed 4/4. The incremental state test passed 4/8, with both controls passing only in the original encoding. Intervals use 16,000 paired file draws with .025/12 tails conditional on three fits. Files can share source properties. The result is specific to this collection.

## Is this just fewer opportunities to copy?

In a post hoc check we aligned the actual byte offsets. Both encodings could copy at 14,020 positions. A further 11,620 occurred only under the original encoding and 1,628 only under free merges. We checked that every shared position had the same preceding bytes and continuation vote. We also reproduced the original per-window costs from the saved gate weights.

For dot attention the incremental state gain differed by 2.181 millibits per overall byte across encodings. The shared positions accounted for 1.452 [1.123, 1.803], or 66.6% of this difference. Radial attention gave 1.445 [1.116, 1.794] out of 2.194, or 65.9%. These are descriptive 95% paired file intervals. Roughly two thirds of the gap persisted at identical positions. Tokenization also changes the base probabilities, learned representations and calibration. We cannot attribute this difference solely to hidden geometry.

[Study design](PLAN.md) · [Primary estimates](summary.json) · [Shared-position estimates](shared.json) · [Aggregate checks](check.py)

Run python3 check.py to verify the public identities. The scripts document methods and use definitions from the earlier [byte pointer](../byte-pointer/) and [matched-byte reader](../byte-readers/) studies. Text, per-window predictions and HPG paths containing individual data are omitted. The first alignment replay used a missing array key. Correcting its suffix allowed all six replays to complete with identical original scores.
