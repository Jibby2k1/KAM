# Can a simpler model learn from one that combines the whole history?

Yes, on these two external sensors. We trained a student that has to process each half separately. It copied the probabilities of a joint model on unedited phone histories. The student closed more than half the measured gap between reconstructing additive scores after training and training an additive model from the start. It even slightly outperformed the label-trained additive model on both external sensors. On new phone participants it did worse.

![During training, the student approaches its teacher's probabilities. It beats the label-trained split model on two external sensors and loses on phone data.](student.png)

## Matched comparisons

All entries are calibrated negative log likelihood in nats per next symbol. Lower is better. Each row uses three paired starts. The last two columns use the same split model as the third column. Only the training targets change.

| Sensor | Joint teacher | Split, labels | Split, joint teacher | Split, split teacher |
|---|---:|---:|---:|---:|
| MHEALTH | 2.5234 | 2.5209 | 2.5183 | 2.5240 |
| Daily and Sports | 2.2644 | 2.2681 | 2.2639 | 2.2688 |
| Phone | 1.9744 | 1.9947 | 1.9989 | 1.9999 |

The joint teacher sees all nine symbols together. The split learner processes two four-symbol chunks, appending the latest symbol to both, and averages the class scores. A fixed teacher supplies probabilities over 16 possible next readings. A student minimizes cross-entropy against those probabilities, equivalent to minimizing KL from teacher to student. Teachers previously trained on these labels. Students receive no hard label term.

## What passed?

**Can training on intact histories recover more than half the gap?** For each participant, average the losses of the joint model's 32-reference reconstruction and the directly trained split model. Subtract the joint teacher student's loss. Positive values clear the midpoint. This test passed on both external sensors.

| Millinats saved per prediction at update 128 | MHEALTH | Daily and Sports |
|---|---:|---:|
| Relative to midpoint | +14.79 [11.48, 18.51] | +11.29 [8.89, 14.34] |
| Relative to student of split teacher | +5.67 [4.43, 6.75] | +4.88 [3.31, 6.71] |
| Relative to label-trained split | +2.63 [1.31, 3.81] | +4.25 [2.37, 6.50] |
| Relative to joint teacher | +5.12 [3.16, 6.75] | +0.56 [−2.67, 3.86] |

**Does the teacher's architecture matter enough?** The secondary rule required five millinats of mean savings on each sensor over learning from a split teacher. It failed on Sports, where the estimate was 4.88. Both tests also required positive gains for all starts and positive adjusted lower bounds. The other rows are descriptive. The student lost 4.25 millinats to the label-trained split model and 24.50 to the joint teacher on the original phone dataset.

## Interpreting the effect

The split teacher was easier to copy. Its final calibrated divergence from its student was 0.60 and 0.72 millinats on the two external sources. For the joint teacher those values were 13.80 and 19.35. Yet the student learning from the harder teacher predicted better. Agreement with a teacher and agreement with actual outcomes are separate objectives.

Calibration also matters. Before fitting offsets and a scale on separate people, the joint teacher's student beat the label-trained split model by 25.49 and 12.33 millinats. Most of this difference shrank with calibration. This study cannot separate the effects of softer targets, regularization, and specific information in the joint teacher. It provides no evidence for a KAM advantage.

## Design and checks

We reused the [trained control study](../trained-control/README.md), its 128-update teachers, calibration protocol and previously examined panels. Score 111,960 predictions from eight people on MHEALTH, 53,760 from six on Sports and 8,168 from six on Phone per start. Keep arms paired within participant and average equally across participants and starts. Report 50,000 paired participant bootstrap draws at seed 1406, conditional on calibration and three fits. Each of the two decision families adjusts 95% intervals across its two external comparisons. The remaining intervals use the same quantiles for description.

Each of six students trained on 3,680 phone windows with identical initialization per start, minibatch order, AdamW schedule and 1,835,008 target exposures as the original split learner. We cached training-only probabilities at temperature one. A teacher fit and its forward pass add compute. We scored updates 8, 32, 64 and 128 without selecting checkpoints. CPU reference probabilities and relative gradient errors were within 0.000001. CPU and GPU evaluation logits agreed within 0.000002 on checked prefixes. The 240 prior participant losses replayed within 0.000000001 nats. All 1,200 summaries passed consistency checks.

[Loss, accuracy and teacher divergence](metrics.csv) · [Paired contrasts in nats](tests.csv) · [Audit](audit.log)
