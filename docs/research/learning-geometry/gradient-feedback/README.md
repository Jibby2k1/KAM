# When training pushes back against optimizer memory

After one batch we gave two decoders identical weights. One retained a change to its optimizer's gradient average. **On 64 different abstracts, the optimizer change helped after four steps in all six main settings. By eight steps, the weight-only copy led in four of them.** The other two comparisons were inconclusive. The metric asks which token comes next given that we already know whether it is new to the prefix. It leaves open the harder question of how well the model predicts the next token without that information.

[Explore the gradient response and the angle between updates](https://www.raulv.dev/KAM/results.html#gradient-feedback)

![Within-group effects under different batch orders and streams](streams.png)

| Intervention and data after the intervention | Original order, step 4 | Original, step 8 | Reversed, step 4 | Reversed, step 8 |
| --- | ---: | ---: | ---: | ---: |
| Middle of epoch | +3.078 | −0.444 | +3.081 | −0.425 |
| Epoch boundary, change stream | +3.365 | −0.764 | +3.549 | −0.639 |
| Epoch boundary, keep stream | +3.311 | −0.704 | +3.576 | −0.553 |

Units are millinats saved per original target relative to copying the weights. The adjusted intervals exclude zero for all entries except both middle-of-epoch measurements at step eight. A stream change was unnecessary for the reversal at a boundary. The direct differences between declines were inconclusive. We cannot conclude the boundary caused the reversal, that the two streams are equivalent or that the reversal occurs in every setting. Removing the largest DOI registrant group preserved all twelve point-estimate signs.

## A geometric check in the original parameter space

On the original 32 abstracts' training runs, we asked how the motion inherited from the optimizer relates to the response of later gradients. Imagine walking along a vector T determined by the inherited gradient average. Training moves the weights again by a vector G as later gradients respond. A separate vector D accounts for changes to adaptive scales. The observed gap X equals T + G + D up to a small residual R.

![Median angle bounds from full-dimensional vector lengths and the size of each component](angles.png)

Even without storing the coordinates, the lengths impose a constraint. The length of T + G cannot exceed the combined lengths of X, D and R. For two long vectors to add up to something short, they must point largely against one another. The [cosine bound and Lean proof](angle/README.md) make this precise.

At each lag from four through eight, the lower bound on the angle exceeded **120 degrees in all 192 cases** (16 starts × 2 attention rules × 2 target policies × 3 intervention times). These share training histories. At lag eight the median angle was bounded between 147.9 and 161.3 degrees. The shaded region represents geometric bounds from recorded norms, not a confidence interval or a projection onto a chosen plane. These Euclidean measurements depend on parameterization. They do not determine the sign of a prediction change. [Angle table](angles.csv)

## Why can the advantage disappear?

In the [earlier experiment](../delayed-update/README.md), one training batch changed AdamW's running gradient average. One update later we copied the resulting weights into a control while retaining the control's optimizer history. The two decoders then made the same predictions. When the stored gradient changed the weights again, their subsequent gradients could differ. That feedback was large enough to change the direction of the result.

### Replay on 32 previously examined abstracts

Take the weight copy as a reference. Measure the loss saved within the correct group, where the group tells us whether a piece is new to its prefix. Positive values favor the intervention. A millinat is one thousandth of a nat per original target.

| What happens after matching the weights? | Four updates after intervention | Eight updates after intervention |
| --- | ---: | ---: |
| Carry the inherited first moment forward with reference gradients and scales | +5.119 | +7.402 |
| Recompute gradients but keep the reference adaptive scales | +2.811 | −0.706 |
| Recompute both gradients and scales | +2.974 | −0.793 |

At lag eight, letting the gradients respond while keeping the reference scales reduced the conditional advantage by 8.108 millinats [3.198, 12.806]. Changing from fixed reference scales to the ordinary adaptive trajectory cost a further 0.087 [−0.010, 0.179]. That last difference remains unresolved. The reduction due to gradient feedback grew by 5.800 [2.366, 9.184] between lags four and eight.

**Freezing the gradient response is not a training recommendation.** The passive calculation saved 7.402 within the correct group at lag eight but cost 10.770 on identifying the group itself. The raw decoder lost 3.368 overall. The sign of one component can mislead us about actual prediction quality.

![Gradient feedback and the three paired comparisons](transport.png)

### Accounting for the weight difference

In each coordinate, a stored first-moment gap shrinks by the momentum coefficient at each step. The current clipped gradient difference adds a new term. AdamW scales both by a coefficient that depends on the second moment. A difference in these coefficients supplies a third term. Multiplying previous weight differences by the decay factor and adding the three terms gives a step-by-step accounting of the parameter gap.

[Derivation, worked scalar example and 17 Lean statements](math/README.md). The proof concerns exact arithmetic with supplied gradients. The maximum observed coordinate error in the numerical reconstruction was 0.00000184 or less. A reconstructed final weight vector is distinct from a model trained under altered conditions. In particular, the endpoint labeled TG uses gradients recorded on the original trajectory. The live control recomputes its own gradients after each edited step.

[Tests](tests.csv) · [Trajectory effects](effects.csv) · [Norms and residuals](geometry.csv) · [Order-averaged contributions](credits.csv). T denotes passive carry, G the response of the first moment to changed gradients, and D the direct change in adaptive scale. Some hybrids are far from the realized trajectory. At lag eight G alone lost 24.481 millinats within the group. The hybrids are diagnostic. They do not uniquely partition learning into independent causes.

The follow-up used 16 paired starts, hard and smoothed targets, dot and radial queries, three interventions and the same 32 documents. We used 50,000 paired crossed draws over starts and documents, seed 81311 and percentile tails 0.025/6. The three contrasts at lag eight and their changes since lag four form one family. [Separate analysis by intervention time](timing.csv) used seed 81302 and tails 0.025/24. Only the middle intervention at update 256 had a clear negative conditional contrast at lag eight under that adjustment.

## What changed in the new-document test?

We took 64 previously unscored English abstracts from the overflow of an earlier Europe PMC intake. These were already available as text to the screening process. The 23 journals recur in the archive. This tests different papers, without establishing publisher or chronological transfer. Each centered window supplies 150 predictions, or 9,600 targets in all.

Admission excluded previous identities, titles, shared author keys, duplicates and long shared spans. The screen covered historical windows, earlier admitted papers and tokenizer exposures. Direct checks found no shared 16-piece span with training, replacement or earlier abstract windows. Short phrases do recur. One DOI registrant prefix accounts for 39 papers. A prefix is an imperfect proxy for publisher. See [sensitivity checks](sensitivity.csv) for the effect of omitting the largest prefix and changing the weighting of journals.

### Altering the next eight batches

Use 16 starts, dot and radial queries and hard and smoothed supervision. In each of the first three epochs omit the helper correction for one decoder step (both decoder and helper still train) and transplant the first moment difference from the uninterrupted run. The control copies the resulting model weights after the next step, keeping its own optimizer history. Both models then resume training on identical batches within each comparison. Other controls leave the optimizer untouched, flip signs of the moment changes or take the uninterrupted update. The weights match exactly at the first step for the primary pair.

| Regime | Intervention step within epoch | Subsequent data |
| --- | ---: | --- |
| Within | 64 | Same stream |
| Near | 124 | Four batches from the same stream, then four across the boundary |
| Switch | 128 | Next epoch with the usual quarter of training rows replaced or restored |
| Continue | 128 | Same next-epoch indices with the prior stream retained |

The second order reverses the eight batches within each teacher block. For the primary comparisons this changes which four batches have been seen at lag four. At lag eight the full batch set matches. Continuing still reshuffles the data. The teacher excludes the block being trained and is recomputed on the applicable stream. Only switch versus continue isolates the stream choice at the same initial state and schedule. Within versus switch also changes the intervention time. Near is descriptive.

For each timing, average the three epochs and four settings equally. Compare loss within the correct group, position control minus first-moment transplant. Positive means the transplant helps. A reversal requires a positive lower limit at lag four and a negative upper limit at lag eight for the same regime and order. The family covers 12 level comparisons (three regimes, two orders, two lags) and four differences of declines (switch versus continue and switch versus within, separately by order). Draw 50,000 paired bootstrap samples of starts and whole journals independently with replacement. Keep the original article weighting, seed 81301 and percentile tails 0.025/16. [Adjusted decisions](decisions.csv) are in millinats per target.

[Descriptive means](means.csv) use the skipped decoder as reference. Raw excludes the helper. Own retains the copy's helper. Pooled uses one scalar fitted jointly on the two primary decoders and 128 separate archived abstracts for each comparison. No scored abstract was used to fit this calibration.

An [independent reconstruction](audit.csv) reproduced the decisions. The average hides substantial variation. At the third boundary all four lag-eight estimates favored the transplant by 0.565 to 0.636 millinats. These epoch breakdowns are exploratory.

## Does deleting the trace improve ordinary predictions?

**No. Keep the uninterrupted optimizer.** The previous comparison measured how well a decoder chose a token when told its group. Here it has to predict the token unaided. The geometric opposition suggested a possible correction. The prediction test ruled it out in this setting.

![Loss saved by deleting a single contribution after four updates](finite/finite.png)

We reused the 64 abstracts after examining them. This exploratory test took the standard training trajectory at steps 128, 256 and 384. For one step record the difference h in the gradient average when the decoder uses the helper correction versus omitting it. Four updates later subtract 0.9⁴ h from the uninterrupted average. This removes the direct surviving contribution. The weights, second moments and feedback already accumulated stay in place. All copies then train normally.

The length control keeps the original adaptive direction at step five and rescales its gradient average to match the edited adaptive step length after division by the shared denominator. It retains that rescaled average. The comparison excludes common weight decay from length matching. Maximum measured relative mismatch was below 0.00004%. The separate sign control flips individual coordinates of the subtraction at random.

| Extra loss from deletion, millinats per target | Step 8 | Step 16 |
| --- | ---: | ---: |
| Raw vs uninterrupted | 0.828 | 0.528 |
| Raw vs length control | 0.753 | 0.448 |
| Calibrated vs uninterrupted | 1.977 | 0.495 |
| Calibrated vs length control | 1.900 | 0.416 |

For calibration, fit a shared shift on the uninterrupted and edited copies using 128 separate papers. Average equally over the three intervention times and four query and training combinations. Use 50,000 paired resamples of 16 starts and 23 journals with seed 81342 and percentile tails 0.025/8. Advancement required a reduction in all eight comparisons with simultaneous intervals excluding zero. **All eight intervals instead showed harm.** An independent reconstruction agreed. This tests a single deletion at one chosen duration. It leaves longer-run training and other memory rules open.

The tables below use the opposite sign convention to the cost table above. Positive savings favor deletion. C denotes uninterrupted training.

[Adjusted intervals](finite/tests.csv) · [All controls](finite/effects.csv) · [Length checks](finite/lengths.csv) · [Breakdown by intervention, query and supervision](finite/setting.csv)

### Why the angle cannot tell us which model wins

![The same two updates reverse their ranking under a different readout](readout/readouts.png)

The model turns a change in weights into a change in token probabilities. Reverse the sign of one readout and the exact same motion can change from helpful to harmful. The [worked two-token example](readout/README.md) includes formal proofs of both rankings and the length control.

## Which part of the training schedule matters?

At both step 128 and step 384, the training data change from stream A to stream B. The lag-eight result differed across those two boundaries. We replayed both transitions, changing three things independently.

* **Parent** selects the early or late training state including weights, optimizer counters, moments and helper.
* **Batch sequence** selects the final A batch and next eight B batches, including their teacher inputs.
* **Learning rate** selects the early or late nine-step schedule for all trained components.

The experiment crosses all eight combinations, averaging two batch orders, dot and radial queries and both training objectives. We compare within-group loss for the weight copy minus the first-moment transplant eight steps later. A positive value favors the transplant. Each factor must point the same way with adjusted intervals excluding zero in all four matched comparisons. A sign reversal requires all four early cells below and all four late cells above zero with the same adjustment. We used 50,000 paired resamples of 16 starts and 23 journals, seed 81348, tails 0.025/27 across eight cells, seven factorial contrasts and twelve matched comparisons. This diagnostic reuses the 64 abstracts. A parent effect would leave the contributions of weights and optimizer state unresolved.

Changing the schedule while keeping the early parent helped by 2.291 [0.668, 4.136] and 2.025 [0.385, 3.838] millinats, depending on batch sequence. With the late parent, estimates were 0.837 [−1.059, 2.908] and 0.509 [−1.115, 2.384]. The marginal schedule effect was 1.416 [−0.114, 3.200]. All four late schedule cells favored the transplant, but no factor met the general direction or reversal criterion. These conditional results do not justify an optimizer change. Diagonal replays matched in both orders. [Results](boundary/tests.csv) · [Breakdown](boundary/effects.csv) · [All controls](boundary/means.csv)

![Matched contrasts at two training boundaries](boundary/cross.png)
