# Does longer training context teach better use of short histories?

![Loss differences and geometry of the response](geometry.png)

Two small dot-attention models see the same nine motion symbols at test time. One trained with up to nine symbols and one with up to 64. The longer-context model assigns more probability to the right next reading on two external sensors. It loses on new people from the original phone dataset. A single confidence adjustment explains part of this tradeoff. Even when we fix the size of each change to the scores, **which symbols gain probability** still matters.

The test for greater reliance on recent history failed. This is a control study of training context in dot models. It supplies no evidence that KAM beats dot attention.

## Forecasts on separate people

Predict the next of 16 quantile bins of acceleration changes. The models share initial weights per seed, two layers, three heads, width 48, phone training examples, 128 updates and absolute positions. The training histories differ in length and compute. Score positions 9, 16, 24, 32, 40, 48, 56 and 64 with the preceding nine symbols visible. Use identical paired starts 3511–3513. For each source, fit a positive multiplier and 16 additive score offsets per model by minimizing calibration loss with a small squared offset penalty. A smoothed transition table predicts from only the latest symbol using those same calibration people.

| Evaluation source | People | Predictions per start | Transition table NLL | Short NLL | Long NLL | Short / long accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MHEALTH | 8 | 111,960 | 2.5098 | 2.5203 | **2.5017** | 16.54 / 16.87% |
| Daily and Sports | 6 | 53,760 | 2.2912 | 2.2658 | **2.2449** | 21.78 / 22.66% |
| Phone | 6 | 8,168 | 2.2064 | **1.9776** | 2.0152 | 27.00 / 26.33% |

NLL is mean negative log probability in nats, lower is better. Average within each person, then equally over people and starts. The transition table reached 17.41% on MHEALTH. The long model's 8.07 millinat advantage over that table has an interval crossing zero. All panels were previously inspected. Confidence intervals condition on three fits and the calibration people. Repeated windows from one wearer count as one participant for resampling.

[UCI phone HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) supplies training data and bin boundaries. Use the first three sorted test participants for calibration. For [Daily and Sports](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) and [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset), participants 1 and 2 set bin boundaries and supply calibration targets. Use first-axis torso and chest acceleration respectively. Exclude repeated raw spans in sports. This is target-domain calibration. No activity recognition is being scored.

## A failed test for stronger dependence on history

Take two examples from a person at the same prediction step ending in the same symbol. Exchange forecasts. If the earlier eight symbols carry useful information, assigning the wrong history can hurt. We averaged over every eligible alternative for each prediction. One phone example had no alternative and was left unchanged.

| Extra loss from exchange, millinats | Short | Long | Long minus short |
|---|---:|---:|---:|
| MHEALTH | 160.14 | 157.31 | −2.83 |
| Sports | 278.53 | 275.27 | −3.26 |
| Phone | 412.29 | 336.96 | −75.33 |

We required a larger exchange cost and better calibrated predictions on both external sensors in each start with adjusted lower bounds above zero. Only the prediction requirement passed. Exchange cost depends on score scale. In a paired swap, class offsets and softmax normalizers cancel. The multiplier remains.

**Why the average can tell a different story.** Suppose two donor histories assign probabilities 0.1 and 0.9 to the actual symbol. Picking one at random costs an average of 1.204 nats. Averaging their forecasts first gives probability 0.5 and costs 0.693 nats. The 0.511 gap is the penalty for variation in the assigned probabilities. In symbols it is log(mean p) − mean(log p), always nonnegative. The [Lean proof](Pooling.lean) covers positive probabilities, normalized nonnegative weights and the two-way swap identity. [Axiom audit](proof.log).

The longer-context model lost 10.83 and 23.88 millinats more than short when replacing each forecast with the donors' mean probability vector on MHEALTH and sports. Its penalty for variation was 13.66 and 27.14 smaller. Subtracting the latter from the former recovers the exchange results. This resolves the apparent contradiction. The pooled forecast uses other test inputs and is only a diagnostic.

## Swapping the size and direction of a response

Subtract each forecast's mean logit across classes. Estimate a baseline vector on calibration people for each latest symbol and step. Write the centered vector as baseline + length × unit direction. For example, a residual (3,4) has length 5 and direction (0.6,0.8). Swapping in (0.8,0.6) keeps length 5 but changes the residual to (4,3). In the experiment the vectors have 16 coordinates.

Cross short and long choices for all three components. Average each component's contribution over the six possible replacement orders. The three contributions sum to the calibrated difference.

| Millinats saved by longer context | Baseline | Length | Direction | Total |
|---|---:|---:|---:|---:|
| MHEALTH | 7.14 | 5.16 | 6.26 | 18.56 |
| Sports | 0.45 | 11.29 | 9.19 | 20.92 |
| Phone | −2.77 | −10.59 | −24.28 | −37.64 |

Rounding affects sums. The direction term was positive across all starts on both external sensors, including when the baseline depended on the latest symbol alone. Adjusted intervals with the step included were [4.28, 8.09] and [7.15, 11.59]. Phone reversed [−27.35, −20.11]. This follow-up uses a chosen logit geometry. Equal length does not guarantee equal entropy. These interventions localize a predictive difference at the output and do not identify an internal circuit.

## The spline did not rescue transfer

In the preceding test on fresh MHEALTH evaluation people, a piecewise linear output correction used the current symbol and the mean distance of the eight preceding bins from 7.5. Phone training targets set all coefficients. No target-domain score calibration entered this comparison. The spline raised NLL by 0.09539 against short, 0.06961 against linear and 0.07832 against shuffled bin geometry. Its effective basis rank was 73 against 80 for the shuffled and polynomial controls. All had 1,280 nominal coefficients. [Uncalibrated results](mhealth-scores.csv).

For original probabilities p and a logit change d, the slope of loss at zero is the p-weighted mean change minus the true symbol's change. Mean slopes were positive in all three MHEALTH starts. By convexity every positive common rescaling therefore raises average loss on this sample. [Weighted proof](Direction.lean) · [Axiom audit](direction.log). A spline approximating the network's hidden behavior and a spline trained directly to predict the next reading solve different problems.

## Audit trail

[Calibration and swaps](scores.csv) · [Table and remainder](cross.csv) · [Geometry](shape.csv) · [Fit multipliers](fit.log). Effects use natural logs before multiplication by 1,000. In scores.csv, raw, scale and affine are short minus long loss. Extra is long minus short exchange cost. In shape.csv, pos 1 includes step. The raw spline table reports each comparator minus spline. Intervals use 50,000 paired participant draws and four-way Bonferroni adjustment for the main tests and separately for each follow-up. Other intervals are descriptive. The spline comparison uses separate three- and four-way columns.

The CSVs contain aggregates. Raw readings and individual forecasts are excluded. The proofs check the stated inequalities and identities. Numerical replay separately checked the network and scoring calculations.

Run the two independent proof files separately under Lean 4.23.0 and Mathlib 4.23.0. They share the same supporting theorem name.
