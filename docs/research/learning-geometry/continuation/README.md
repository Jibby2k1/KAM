# What does a decoder learn about when a run will end?

**The trained state carried a useful signal. A table of three visible features predicted digit continuation better on average.** The table used the number of pieces in the current run, the token immediately before the run and the current token. We then gave the table control of one decision in a small decoder. Most of the improvement on federal bills came from spaces. The result on news was inconclusive.

![Predictions of continuation and their effect on total loss](continuation.png)

## Reading a state is different from improving a prediction

Suppose a prefix ends in two pieces made entirely of digits. We ask whether the next piece will also be numeric. We train a logistic classifier on the final 96-dimensional state, with the decoder frozen. We also fit the same classifier to an untrained network and shuffle trained predictions within the same run length at evaluation. The latter control averages losses from 32 permutations.

| Predictor | Federal bills | Reuters |
|---|---:|---:|
| Length table | .682 | .620 |
| Linear spline of log length | .666 | .623 |
| Cubic polynomial of log length | .674 | .621 |
| Untrained state | .632 | .602 |
| Dot state | .634 | .594 |
| Dot shuffled | .742 | .761 |
| Spline state | .634 | .593 |
| Spline shuffled | .742 | .762 |
| Table with all three features | **.449** | **.549** |

Entries are mean binary log loss in nats per eligible digit event. Lower is better. The length spline has hinges at two and four pieces. The spline state instead comes from a decoder with learned nonlinear query projections. The state carried information beyond length alone, but shuffling can also break token identity. Both architectures beat the shuffle with adjusted intervals above zero for savings. Neither established improvement over the untrained state. The table advantage over the trained probes was clear on bills and unresolved on news. Only four of twelve required tests passed.

## One editable decision

For a target in a class with total probability p, write its probability as p times its conditional probability r within the class. Replace p by q and leave r alone. The saving on that target is log(q/p). For an exit use log((1−q)/(1−p)). These are exactly the binary log loss savings. A model can therefore improve its next-token loss without getting any better at choosing between two digits.

[Lean 4.23 proof](Hazard.lean) and [axiom audit](Hazard.log) verify the finite mass sum, realized-class log identity and preservation of conditional odds. We checked the original loss and logit gradients on 128 positions per condition before changing probabilities. Direct reweighting and an independent probability calculation agreed to 1e−11 nats per window on native and edited losses.

We applied one common rule to spaces, pure ASCII digit pieces and pure ASCII punctuation pieces. Ignore runs already in progress when a crop starts. Never infer an exit from the crop ending. Other positions keep their original distribution. The table uses training counts only, with smoothing. Its length estimate is (continuations + 0.5)/(events + 1). At the next level add four pseudo-observations from this estimate and one at probability 0.5. At the final level add five pseudo-observations from the preceding level.

| Sample | Model | Original PPL | Edited PPL | Millinats saved per target with adjusted interval |
|---|---|---:|---:|---:|
| Federal bills | Dot | 43.84 | 42.07 | 41.35 [34.80, 47.83] |
| Federal bills | Spline | 43.80 | 42.03 | 41.27 [34.71, 47.76] |
| Reuters | Dot | 48.77 | 48.71 | 1.13 [−1.61, 3.95] |
| Reuters | Spline | 48.73 | 48.67 | 1.11 [−1.61, 3.93] |

Perplexities average the three individual starts. All twelve point estimates of log loss saving were positive. The two-source requirement failed because the news intervals include zero. For dot, spaces contributed 32.49 of 41.35 millinats on bills. On news, digits saved 1.87 while spaces and punctuation together cost 0.74. Dot top-token accuracy moved from 31.95% to 32.11% on bills and 22.58% to 22.54% on news. Mean 15-bin top-label calibration error increased in all four comparisons. The table is a useful diagnostic with no general deployment recommendation.

## Scope and audit

These previously screened windows were held out of fitting and have been used in earlier research. The [standard training runs](../relative-step/) used 4,096 training windows and three paired starts. The same training examples fit the probes. Each crop contains 150 targets. We checked the frozen input digests and found no shared 32-piece span between training and either sample or across samples. BillSum federal test has 187 works in 186 groups, 28,050 targets and 560 digit events. Reuters-21578 ApteMod has 114 works in 114 groups, 17,100 targets and 754 digit events. Both source families were represented in training. The Reuters sample has no repeated spaces and only one punctuation continuation. Those classes enter its all-token score but cannot support useful standalone claims.

We used 20,000 paired resamples of starts and lexical groups. Each binary diagnostic uses .025/12 tails over two models, two samples and three primary controls. The separate all-token follow-up uses .025/4 tails over four cells. The follow-up was designed after the binary results. Intervals are conditional on the selected panels and do not account for earlier research decisions. Three starts limit precision. The scores describe a small decoder and offer no evidence of a spline advantage.

BillSum and Reuters are used for research. Reuters-21578, Distribution 1.0, credited to Reuters Ltd. and Carnegie Group. No text, document identifiers, model states or per-document losses are distributed.

## Could the state correct the table?

We fitted a second linear probe with the table log odds as a fixed offset. Each training row received table predictions from the other seven folds of a random eight-way window split. This protects the table from its own labels. The underlying decoder still saw the training rows. We used the full training table on the evaluated windows. Logistic fits use mean natural log loss plus 0.0005 times the squared slope norm and an unpenalized intercept.

On digits, adding the dot state cost .0073 nats per event on bills and saved .0038 on news. All twelve adjusted comparisons with the table, an intercept correction and an untrained state were unresolved. On BillSum punctuation, the trained dot correction reduced loss from .251 to .210, compared with .236 for an untrained state. This last contrast is exploratory. It could reflect lexical context beyond the three table keys.

[Binary losses](metrics.csv) · [Binary contrasts](comparisons.csv) · [All-token scores](repair/scores.csv) · [All-token contrasts](repair/tests.csv) · [Offset probes](residual/metrics.csv) · [Offset contrasts](residual/comparisons.csv) · [Check the arithmetic](check.py)

D denotes dot, I learned input splines and Z the untrained state. In the binary tables, lexical denotes the three-feature table. Native in the first table reads the original probability mass. In the offset probe it uses that mass in log odds as a scalar feature. All-token scores use nats per target and fractional accuracy. The three contribution columns sum to the loss saved against the original model.
