# What a teacher says about the other possible answers

Imagine two teachers giving 60% probability to the same answer. The first assigns the remaining 30% and 10% to A and B. The second reverses them. Both have the same confidence and entropy. At a tie between A and B, a student gets the same training loss from either teacher. **Their updates push the student in opposite directions.**

![Equal loss and opposite slopes when two alternative scores are tied](assignments/assignment.png)

[Worked example and 25 checked results](assignments/README.md) · [Why averaging over neighboring bins is optimal for a fixed partition](groups/README.md)

[Independent CPU replay and decision audit](Audit.md) · The calibrated accuracy counts matched exactly. For one uncalibrated model, the CPU run had one extra correct prediction. The audit details a possible tie.

## What actually transferred?

A phone-trained teacher sees nine symbols together. A split student processes the earlier and later halves separately, appending the same most recent symbol to each half. It learns to copy the teacher's probabilities. We changed only those training probabilities. Temperature, training examples, initial weights and schedule stayed fixed. Each altered target uses the actual **training** symbol to decide which mass to protect. No test answers enter a forecast.

On a new sensor, assigning alternative probabilities randomly raised loss by **229.17 millinats per prediction**. But borrowing the ranking from another example with a similar teacher probability for the same answer performed about as well as the original. The intact student lost 2.69 millinats on average against this control, with an adjusted interval spanning zero. We cannot say the exact ranking for each history is necessary.

![Loss on HAR70+ after changing which alternatives the teacher favors](alternatives.png)

| Label information given to the student | NLL | Perplexity | Accuracy | Extra loss vs intact, millinats |
|---|---:|---:|---:|---:|
| All probabilities | 2.1097 | 8.25 | 29.97% | 0 |
| Uniform alternatives | 2.3354 | 10.33 | 28.41% | +225.74 |
| Randomly permuted alternatives | 2.3388 | 10.37 | 28.31% | +229.17 |
| Ranking from another example | 2.1070 | 8.22 | 30.37% | −2.69 |
| Adjacent pairs | 2.1021 | 8.18 | 30.42% | −7.52 |
| Adjacent fours | 2.1767 | 8.82 | 30.07% | +67.01 |
| Interleaved fours | 2.4008 | 11.03 | 26.36% | +291.09 |
| Direct training on labels | 2.1134 | 8.28 | 29.83% | +3.79 |
| Local transition table | **2.0417** | **7.70** | **32.65%** | **−67.93** |

This table reports calibrated predictions on the original HAR70+ evaluation subset. The transition table was fitted on the same calibration people as the neural score correction. It won this comparison. That observation led to the [local transition correction](../local-transition/README.md).

## Which details matter?

The random and borrowed variants retain the correct mass, every probability in sorted order and the target entropy. The first fixes an independent random assignment per training target. The second pairs targets within the same true class and teacher confidence decile, using a random cycle with no self-match. It assigns the recipient's original probabilities in the donor's ranking. It preserves the top alternative 40.7% of the time compared with 6.7% for random assignment. Donors can share a participant. This distinguishes random reassignment from a class-aware substitute. It cannot isolate what a model could learn without any class knowledge. Repeating a single permutation across training passes also differs from averaging over permutations at each update.

For grouping, retain the actual symbol's probability. Distribute the remaining probability of each fixed group equally among the alternatives in that group. Two neighboring bins at a time discarded 0.054 nats of teacher information on training inputs. Four neighboring bins discarded 0.147. Four bins evenly spaced across the range discarded 0.566. The loss in information is a forward KL divergence to a compressed target. Its size alone cannot predict test loss. For nested partitions these costs add exactly by the grouped proof.

![The cost of grouping rose with updates on earlier datasets, while the direction reversed on the new sensor](learning.png)

Grouping in pairs passed the five-millinat noninferiority rule here. Grouping in fours failed. Neighboring fours beat interleaved fours by 224.08 millinats. This compares different retained information as well as different bin geometry. On all three earlier sources, grouping in pairs hurt by the final update. Avoid recommending this transformation across sources.

## Decisions and scope

The primary claim that an intact ranking helps beyond every competing assignment **failed** because of the borrowed ranking. A second claim that the intact student beats both direct training and learning from a split teacher by five millinats failed against direct training. It did beat the split teacher student by 6.29 [5.24, 7.42] millinats. The intact student also lost 47.66 millinats to the transition table on the stricter sample. The main contrasts used equal participant weights, paired starts 3511–3513 and 50,000 paired participant resamples with seed 1506. Intervals adjust within the three assignment tests, two reference tests and three grouping tests separately using Bonferroni tails. Positive effects must hold at each start, meet a mean five-millinat threshold and have a positive adjusted lower bound. For grouping noninferiority the adjusted upper bound and each start must stay below five millinats of harm. Confirmation is conditional on the fits, calibration people and source.

We trained 18 additional 64,336-parameter split models for 128 AdamW updates, using 256 windows of 56 targets per update. Their training set contains 206,080 positions before resampling. Teachers had access to the phone training labels. Student inference uses only history. The original controls replayed all 1,200 participant scores exactly before the first new sensor results were scored. CPU reference logit errors were below 0.000002 on tested prefixes. The initial two replay attempts stopped on an import conflict and a PyTorch buffer error. We fixed the evaluator and used only the successful full replay.

## Source integrity

Use the lower-back x-axis of [HAR70+](https://archive.ics.uci.edu/dataset/780/har70), A. Logacjov and A. Ustad, UCI, [DOI](https://doi.org/10.24432/C5CW3D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Forecast changes in readings, independently of activity labels. The first two participants by file number set the 16 quantile bins and calibrate the scores. The other 16 give 89,584 targets per start at positions 9, 16, 24, 32, 40, 48, 56 and 64. Three thresholds coincided at zero, so bins 7 and 8 were unused. Nonoverlapping input blocks contain 66 readings and span no sampling gaps. At most 768 blocks were selected per participant at evenly spaced midpoints. Exclude later raw blocks sharing a 32-reading span. Of the 1,212 raw exclusions, 1,106 matched only constant stretches. No 32-symbol training overlaps were found. A sensitivity check drops a further 837 evaluation windows sharing 32 symbols, retaining all participants and 82,888 targets. It uses the same fitted calibration. Repeated low-variation patterns limit interpretation.

[Forecasts and training trajectories](metrics.csv) · [Contrasts and decisions](tests.csv) · [Information retained](signal.csv). Losses use natural logs. The CSV compares baseline loss minus candidate loss. The table above uses extra loss relative to the intact student. The stride contrast in the CSV compares two grouped variants. For the count control the raw and calibrated columns both use its local table. Teacher divergence in this study refers to the joint teacher in each scoring condition.
