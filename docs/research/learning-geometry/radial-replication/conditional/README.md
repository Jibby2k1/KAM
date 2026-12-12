# What can the distractors tell you?

In the [first study](../polarity/README.md), independent training bits made both readers better at lookup. That experiment also expanded the set of possible training patterns. We repeated the test with **exactly four equally frequent patterns for each ordered list of names and each question**. In one condition, a partner always gave away the answer by taking its opposite value. In the other, we copied an unrelated bit into the partner instead. The target itself never changed between conditions.

![Examples and all-pattern success on fresh names](conditional.png)

## Hold the amount of variation fixed

Fix the question, record identities and order. Let Y be the requested bit, U an independent fair bit, and X the four values ordered as target, partner and two auxiliary records.

| Training rule | X | Entropy of X | Information about Y in the other records |
|---|---|---:|---:|
| Opposite partner | (Y, −Y, U, −U) | 2 bits | 1 bit |
| Independent target | (Y, U, U, −U) | 2 bits | 0 bits |
| Identical partner | (Y, Y, U, −U) | 2 bits | 1 bit |

Each row has four possible states because either value of Y can occur with either value of U. A copy or a negation of Y tells you Y exactly. When the other records depend only on U, observing all three leaves both answers equally likely. These are exact properties of the training design. They do not estimate information inside the network. The two one-bit conditions performed differently, so the information quantity alone does not explain learning.

## Fresh transfer

The first pass on previously studied names gave gains of 33.42 points for shared dot and 41.22 for split. We then froze a [fresh replication](TRANSFER.md) with disjoint stems, suffixes and starts. Training used 64 new families. Testing used 32 further families, each with four sets of four sibling names. The parser supplies the records. Both readers use dot attention. The split model keeps values out of the keys. All arms used 320 Adam updates, matched example indices and the same 32 starts.

| Reader and training rule | Top address | Individual answers | All 16 correct |
|---|---:|---:|---:|
| Shared, opposite | 43.28% | 70.58% | 41.27% |
| Shared, independent target | 98.01% | 98.62% | 92.22% |
| Shared, identical | 85.42% | 91.65% | 60.99% |
| Shared, random bits | 98.13% | 98.67% | 92.65% |
| Split, opposite | 49.18% | 73.22% | 47.53% |
| Split, independent target | 98.06% | 98.69% | 94.49% |
| Split, identical | 88.33% | 93.25% | 73.90% |
| Split, random bits | 98.00% | 98.66% | 94.27% |

One error in any of 16 assignments fails a query. There are 512 queries per start and 8,192 answers. A fixed character matcher solved every case. The random reference samples independent record bits on the same number of training rows and is descriptive.

Relative to the opposite partner, the independent target gained **50.95 points** [29.89, 71.53] for shared dot and **46.96** [25.95, 67.91] for split. Both passed the ten-point lower-bound requirement. Relative to the identical partner, gains were 31.23 [28.96, 33.49] and 20.59 [18.59, 22.74]. Intervals are central 98.75% crossed paired bootstraps over held families and starts, 20,000 draws. They condition on the training inventory. The 32 starts are independent initializations, not 32 training corpora.

## What the proof adds

Consider only the split reader with fixed weights for each question. Let w be the target weight, D the signed sum of distractor weights when U is positive, and g the scalar readout gain. Multiplying the output by the correct sign gives just two possible training margins, g(w + D) and g(w − D). They average to gw. With nonnegative w, both are positive exactly when **g is positive and w exceeds |D|**.

This still allows w = 1/4, for instance with distractor weights 1/4, 1/8 and 3/8 giving D = 0. Such a reader fits the four patterns but fails some unseen assignments. The [earlier theorem](../polarity/Polarity.lean) requires w greater than one half for perfect performance on all 16. [Three Lean proofs](Conditional.lean) check the average, criterion and counterexample with [standard axioms](proof.log). The high held scores are an empirical result. No convergence guarantee follows.

## Scope and reproduction

This is a supervised synthetic result about the correlations in training examples. The intervention also changes relationships among distractors and which patterns accompany each question. It cannot establish the same effect on language pretraining, syntax learning or a KAM advantage.

Use Python and NumPy. The two directories contain the opened panel and the fresh panel respectively. Run these commands from this directory for the fresh replication. The training script launches four CPU processes. The aggregate files also support the plot without training.

```sh
cd transfer
python3 audit.py
bash replicate.sh python3
python3 report.py
cd ..
python3 plot.py
```

[Original plan](PLAN.md) · [Fresh scores](transfer/results.log) · [Opened results](results.log) · [Plot source](plot.py). The transfer rerun reproduced every aggregate array exactly.
