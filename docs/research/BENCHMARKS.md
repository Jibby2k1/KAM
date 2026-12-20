# KAM benchmark scorecard

Updated December 20, 2026 · [Research tree](RESEARCH_TREE.md) · [Research handoff](../../reports/learning_geometry_dec03/HANDOFF.md) · [Experiment index](RESULTS.md) · [Dataset sources and splits](DATASET_PORTFOLIO.md)

The archive contains direct evaluations of small KAM checkpoints, retrieval pipelines with frozen pretrained encoders and readers, and deterministic controls. Each row identifies the comparison and evaluation slice. Scores are paired within rows and cover different systems and splits across rows.


### Which layers help predict memory errors?

[Proofs, figures and aggregate results](learning-geometry/criteria/) · [Interactive error entropy](https://www.raulv.dev/KAM/criteria.html) · [Methods](learning-geometry/criteria/METHODS.md)

Perplexity ↓ on previously examined text. Six ordinary dot readers, same eligible targets and byte denominators as the preceding memory study. The first three supplementary predictors exclude last-token identities during fitting and calibration. The next two allow address reuse. Compare forecasts within each identity policy.

| Forecast | Web, 10,920 targets | Technical, 34,863 targets |
|---|---:|---:|
| Adaptive memory | 211.09 | 226.16 |
| Equal blend | 210.81 | 225.77 |
| One token, both feed-forward responses replaced by affine fits | 211.08 | 226.18 |
| One token, first response replaced | 211.03 | 226.13 |
| One token, both original responses | 210.40 | 225.76 |
| Address and confidence calibration | 209.797 | 225.787 |
| Same calibration plus neighbors at the same pair | 209.793 | 225.786 |

Replacing the first learned response cost 1.433 [0.185, 2.697] Web and 0.796 [−0.128, 1.635] technical bits per 1,000 bytes after dev calibration. Neighbors added 0.010 and 0.0008 over address calibration with both intervals crossing zero. No replacement cleared the controls on both families.

### Does a readable memory signal improve learning?

[Worked example and component swaps](learning-geometry/teaching/) · [Interactive gradient experiment](https://www.raulv.dev/KAM/teaching.html) · [Methods](learning-geometry/teaching/METHODS.md)

Six small dot readers, previously examined data. Only the extra classifier excludes the last token identity during fitting and calibration. Perplexity covers every target, with equal site weights for the technical family.

| Text | Eligible / total targets | Adaptive memory | Equal blend | Calibrated two-token state | Bits saved per 1,000 bytes vs blend, adjusted 95% band |
|---|---:|---:|---:|---:|---:|
| Web, 128 hosts | 2,823 / 10,920 | 211.09 | 210.81 | 210.35 | +1.047 [−1.163, 3.467] |
| Technical, four sites | 8,386 / 34,863 | 226.16 | 225.77 | 225.76 | +0.033 [−1.444, 1.413] |

The trained layers helped on Web. Neither family showed a clear gain over the equal blend. In a separate one-step training diagnostic, a memory-hit classifier beat an identity lookup on 48/48 update groups across fits and checkpoints. Turning toward its gradient cleared 0/12 comparisons on separate diagnostic examples. No training or forecast change adopted.

### Can nearby examples predict when memory is wrong?

[Swap the errors](https://www.raulv.dev/KAM/error-neighbors.html) · [Study and worked proof](learning-geometry/error-neighbors/) · [Accuracy and loss](learning-geometry/error-neighbors/neighbors/means.csv) · [Checkpoint controls](learning-geometry/error-neighbors/origin/means.csv)

Token perplexity, lower is better. Each correction changes the predicted probability that the right answer is among the suggestions. The dot reader and the original 14 inputs to the correction retain the complete prefix. Only the extra features change. Six fixed readers at update 216. Web has 10,920 targets from 128 hosts. Technical has 34,863 from four sites, with equal site weight in log loss. All panels were studied before.

| Forecast or extra features | Web | Technical |
|---|---:|---:|
| Adaptive mixture | 211.09 | 226.16 |
| Earlier blend of two forecasts | 210.81 | 225.77 |
| Similar contexts, excluding matching two-token keys | 210.31 | 225.79 |
| Linear correction with untrained state | 210.94 | 226.18 |
| Linear correction with learned state | 210.07 | 225.75 |
| Refit with only the last two tokens in that state | 210.02 | 225.71 |
| Latest token identity alongside the same cues | 209.84 | 225.83 |

Keeping errors attached to the right examples beat shuffling them within confidence and frequency bands. The learned state beat its untrained counterpart on Web. The comparison with simple suffix features was unresolved. Neither study supports a long-context or pretraining improvement. [28 paired comparisons](learning-geometry/error-neighbors/neighbors/decisions.csv) · [38 state comparisons](learning-geometry/error-neighbors/origin/decisions.csv)

### Which parameters should learn from memory?

[Swap the output matrix](https://www.raulv.dev/KAM/readout.html) · [Study and proofs](learning-geometry/readout/) · [Complete scores and accuracy](learning-geometry/readout/learning/means.csv) · [80 paired tests](learning-geometry/readout/learning/decisions.csv)

Token perplexity at 216 updates with dot attention. Lower is better. Each row uses the same six starts and 1,161,289 training targets per start. Web has 10,920 evaluation targets on 128 hosts. Technical has 34,863 targets on four sites averaged in log loss. “With memory” uses 15% from the same bank on covered tokens. All sources were previously examined.

| Training signal for vocabulary matrix / rest | Web alone | Web with memory | Technical alone | Technical with memory |
|---|---:|---:|---:|---:|
| Ordinary / ordinary | 229.60 | 215.02 | 239.41 | 229.33 |
| Ordinary / mixture | 234.84 | 216.61 | 244.06 | 230.94 |
| Mixture / ordinary | 234.18 | 215.31 | 243.25 | 229.18 |
| Mixture / mixture | 239.61 | 216.26 | 248.29 | 230.53 |
| Half of each loss throughout | 232.26 | 214.53 | 241.74 | 228.92 |

Both split updates were worse than ordinary training without memory. With the bank attached, the third row beat the second on both panels, with no decisive advantage over ordinary training. The projected hinge reader gave the same decision. The half-loss row is a reused reference. Its earlier comparison against ordinary training with memory did not clear the joint rule. Retain ordinary training and evaluate the optional lookup separately.

### Does the total learning weight explain the cost of memory?

[Interactive experiment](https://www.raulv.dev/KAM/compensation.html) · [Evidence and proofs](learning-geometry/compensation/) · [Complete scores](learning-geometry/compensation/training/means.csv) · [All 36 comparisons](learning-geometry/compensation/training/decisions.csv)

Dot reader token perplexity at update 216. Each column uses the same six starts. Web has 128 evaluation hosts and 10,920 targets. Technical has 34,863 targets from four sites, with equal site weights in log loss. Smaller is better. Fixed memory means 15% probability from the two-token lookup on covered rows. These are the same opened sources as in the earlier memory study.

| Training | Web alone | Web with memory | Technical alone | Technical with memory |
|---|---:|---:|---:|---:|
| Ordinary | 229.60 | 215.02 | 239.41 | 229.33 |
| Mixed | 239.61 | 216.26 | 248.29 | 230.53 |
| Uniform weight per eligible batch subset | 229.57 | 214.29 | 239.13 | 228.41 |
| Reassigned within frequency and difficulty bins | 231.55 | 215.86 | 241.01 | 229.96 |
| Half ordinary loss | 232.26 | 214.53 | 241.74 | 228.92 |

Holding total weight fixed while changing its assignment recovered most of the standalone loss. The uniform and reassigned rows use an offline reference trajectory. Their memory-assisted results are descriptive. Half ordinary loss improved over mixed training, yet it hurt standalone predictions compared with ordinary training. Neither projected hinge comparison passed the predeclared thresholds. No fresh publisher or general pretraining claim.

### Does training with a memory improve the reader?

[Interactive example](https://www.raulv.dev/KAM/votes.html) · [Study, proofs and code](learning-geometry/votes/) · [All metrics](learning-geometry/votes/training/means.csv) · [Paired intervals](learning-geometry/votes/training/decisions.csv)

Token perplexity at update 216, lower is better. Six paired starts, 1,161,289 training targets each. Web uses 128 evaluation hosts and 10,920 tokens. Technical uses 34,863 tokens across four sites with equal site weight in log loss. Both panels were previously opened. These rows are distinct from the earlier 384-host Web evaluation. Fixed memory mixes 15% of three votes from different hosts when the last two tokens have support.

| Reader | Training | Prediction | Web | Technical |
|---|---|---|---:|---:|
| Dot | Ordinary | Alone | 229.60 | 239.41 |
| Dot | Ordinary | Fixed memory | 215.02 | 229.33 |
| Dot | Fixed memory | Alone | 239.61 | 248.29 |
| Dot | Fixed memory | Fixed memory | 216.26 | 230.53 |
| Projected hinge | Ordinary | Alone | 229.59 | 239.40 |
| Projected hinge | Ordinary | Fixed memory | 215.02 | 229.32 |
| Projected hinge | Fixed memory | Alone | 239.60 | 248.28 |
| Projected hinge | Fixed memory | Fixed memory | 216.26 | 230.51 |
| Dot | Ordinary | Learned logit adjustment | 212.49 | 226.83 |
| Dot | Ordinary | Learned probability mixture | 211.09 | 226.16 |

Training with the fixed bank hurt both standalone readers. Restoring the bank left an unresolved difference on Web and a smaller significant cost on technical text. No architecture gain passed. The final two rows fit prediction rules on 192 separate Web hosts and calibrate on 64. Both improved over their constant controls. The learned mixture did not reliably beat the strongest separate-curve adjustment. [Controls, calibration and limitations](learning-geometry/votes/METHODS.md)

### What changes when every clue survives training?

[Explore the scores](https://www.raulv.dev/KAM/decoding.html) · [Study and proofs](learning-geometry/decoding/) · [All means](learning-geometry/decoding/reader/means.csv) · [Paired comparisons](learning-geometry/decoding/reader/contrasts.csv)

On the existing synthetic blocks, the projected bilinear reader preserved every input at every checkpoint. For uniform inputs and a positive interaction, the best logistic reader improved its gain over a coin from .05548 to .18080 nats per answer. Available Shannon information stayed at .19274 nats. At step 96 rescaling the features while restoring prediction weights changed the raw matrix score from .20095 to .12641 at half the root mean square pair distance. Both whitened scores were .12977.

| Reversed shortcut at step 96 | Trained | Refit on learned interactions | Refit with linear terms too | All 28 pairs | Best logistic on frozen features |
|---|---:|---:|---:|---:|---:|
| Positive rule | .53821 | .51974 | .56980 | .51537 | .51050 |
| Negative rule | .53184 | .51745 | .56465 | .51348 | .50949 |
| Noisy training | .56308 | .53919 | .59386 | .53450 | .51896 |

Lower expected log loss is better. Average over 24 blocks and three starts, evaluated using all 256 inputs and the exact label law. Refits used the original training and calibration sets. The final column is an oracle with access to true test probabilities. Pair-only heads exploit a symmetry of this task. The comparison reuses the original simulations and supplies no further transfer result.

### Can a training penalty help a reader ignore a shortcut?

[Interactive calculation](https://www.raulv.dev/KAM/errors.html) · [Derivations and all controls](learning-geometry/errors/) · [Reversed tests](learning-geometry/errors/projected/decisions.csv) · [Familiar tests](learning-geometry/errors/projected/familiar.csv)

These are simulated two-slot memories. A rule selects the more likely address. Answers are noisy even at the correct address. Each row gives mean expected nats per answer under a reversed shortcut, lower is better. Each training block uses 48 fit, 32 calibration and 128 new test sources of 16 examples, with three paired starts. The follow-up uses 24 independent blocks.

| Signal | Update | Ordinary spline | Original penalty | Projected penalty | Bilinear dot | Pairwise ridge |
|---|---:|---:|---:|---:|---:|---:|
| Agreement | 32 | 0.63868 | 0.71258 | 0.60307 | 0.57190 | 0.51587 |
| Agreement | 96 | 0.54751 | 0.54631 | 0.54583 | 0.53768 | 0.51587 |
| Disagreement | 32 | 0.63375 | 0.70983 | 0.60249 | 0.57443 | 0.51731 |
| Disagreement | 96 | 0.55199 | 0.55024 | 0.54928 | 0.54259 | 0.51731 |
| Noisy training labels | 32 | 0.76358 | 0.86321 | 0.71695 | 0.62185 | 0.53665 |
| Noisy training labels | 96 | 0.57530 | 0.57710 | 0.57436 | 0.56867 | 0.53665 |

Projected versus ordinary spline passed all three early gain checks under reversal. Under the familiar distribution the improvements were positive and smaller than .01 nat. None of the six required final gains over ordinary spline or bilinear dot passed in either analysis. The original wording allowed two readings of the test condition. Both are reported on the same draws with adjustments within each reading. The [first study](learning-geometry/errors/direct/decisions.csv) used 16 different blocks and found no predictive advantage on any of its 15 required comparisons. These comparisons measure synthetic learning dynamics, with no text or general pretraining claim.

A [fresh bilinear replication](learning-geometry/errors/bilinear/decisions.csv) used 24 additional independent blocks and explicitly tested reversal. At update 32 the projected penalty saved .00904, .01019 and .02045 nats versus ordinary bilinear training across the three signals. The first saving missed the .01 minimum. All three gains were below .00005 nats in absolute value at update 96. Eight of nine early comparisons, zero of three persistence checks and all eleven safety checks passed. The penalty has an early effect in this generator. No lasting improvement was demonstrated.

### Does bending a query help the model learn?

[Worked example](https://www.raulv.dev/KAM/levels.html) · [Proofs and training curves](learning-geometry/levels/) · [All scores](learning-geometry/levels/text/scores.csv) · [Paired differences](learning-geometry/levels/text/contrast.csv)

The Web test and four technical collections were previously opened. Six starts per reader, 216 updates, 1,161,289 training targets and 67,927 evaluation targets per start. Lower bits per byte (BPB) and perplexity are better. Technical averages site losses equally before exponentiating token loss. The original dot reader was replayed. The other three each learned 96 extra coefficients.

| Query | Web BPB | Web perplexity | Technical BPB | Technical perplexity |
|---|---:|---:|---:|---:|
| Original dot | 2.635697 | 228.54 | 2.685561 | 239.41 |
| Linear gain | 2.635651 | 228.52 | 2.685543 | 239.41 |
| Smooth bend | 2.635611 | 228.50 | 2.685509 | 239.39 |
| One-knot spline | 2.635547 | 228.47 | 2.685483 | 239.38 |

The spline improved the mean slightly against all three readers and both frozen edits. None of ten comparisons reached the prespecified 0.001 BPB threshold. In a separate paired synthetic task, spline and ReLU each recovered every address in all eight challenge conditions. The synthetic result measures rule learning with two simultaneous requests. Only the text results measure next-token prediction.

In a [separate training experiment](learning-geometry/levels/dynamics/) with 24 independent panels, rotations and sets of six starts, we computed address accuracy across all 256 input patterns with a reversed shortcut. At the prespecified update 32, the spline led ReLU by 68.30 percentage points [62.92, 73.17]. At update 128 it trailed by 0.29 points [−0.72, −0.01 for spline minus ReLU]. The adjusted interval lies entirely within the prespecified five-point agreement range at the end. This evaluation includes both seen and withheld noise patterns.

### Does training with a fixed memory improve the reader?

[Training study](learning-geometry/training/) · [All arms](learning-geometry/training/summary.csv) · [Paired intervals](learning-geometry/training/contrast.csv) · [Interactive proof](https://www.raulv.dev/KAM/training.html)

All-target token perplexity on previously examined text, six starts and 216 updates. Each model saw 1,161,289 training targets. The memory bank is extra information from 644 separate hosts. Votes add the observed frequencies from three hosts to the corresponding logits. Lower is better.

| Reader and evaluation family | Neither | At test only | Train and test | Train only | Extra training saving at fixed test access, BPB |
|---|---:|---:|---:|---:|---:|
| Dot, Web | 228.54 | 223.79 | 223.85 | 228.68 | −.000143 |
| Dot, four technical sites | 239.41 | 235.67 | 235.63 | 239.45 | +.000097 |
| Projected hinge, Web | 228.53 | 223.78 | 223.84 | 228.68 | −.000145 |
| Projected hinge, four technical sites | 239.40 | 235.66 | 235.61 | 239.44 | +.000096 |

Both text families include every target, 33,064 Web and 34,863 technical. Average token loss across the four technical sites with equal weights before exponentiating. No primary comparison cleared .001 bits per byte, including the one-token training control and the removed-memory test. This does not establish equivalence or a general pretraining advantage.

### Can three past tokens improve a frozen reader?

[Study and worked calculation](learning-geometry/mean/) · [Interactive example](https://www.raulv.dev/KAM/mean.html) · [All 12 vote rules](learning-geometry/mean/votes.csv) · [Learned comparisons](learning-geometry/mean/routing.csv)

A vote after matching the last two tokens at any position reached 16,973 of 67,927 predictions. Matching position too reached 1,199. Each of three earlier passages adds one third to the logit of its observed continuation. The two-token rule beat both the unchanged reader and a one-token rule with identical coverage on both families in two adjusted checks.

| Opened text, six starts | Eligible / all | Base perplexity | Vote perplexity | Mean error perplexity | Top-one, base → vote | Vote saving, bits per byte |
|---|---:|---:|---:|---:|---:|---:|
| Web | 8,587 / 33,064 | 228.54 | 223.79 | 223.75 | 9.55% → 10.14% | .010198 |
| Four technical sites | 8,386 / 34,863 | 239.41 | 235.67 | 235.62 | 9.62% → 10.08% | .007708 |

Technical means weight the four sites equally. All positions count. Subtracting the three earlier forecasts as well produced a small, unresolved change. A separate 108-fit experiment found no qualifying improvement from learned centered routing. A hindsight oracle could exceed the mean at matched update budgets. The useful vote requires a separate bank and leaves reader weights unchanged. These diagnostics establish no neural pretraining advantage.

### Which prediction benefits from a familiar reference?

[Worked proof and controlled comparison](learning-geometry/symmetry/) · [Interactive example](https://www.raulv.dev/KAM/roles.html) · [32 decisions](learning-geometry/symmetry/contrasts.csv) · [Full score table](learning-geometry/symmetry/summary.csv)

Six paired starts and 1,008 small fits tested a frozen reader on previously examined text. Reference and query columns report millinats saved per match when the projection saw the scoring reference during fitting, relative to alternative references. Positive means better. The last two columns instead compare the original reader with a correction fitted without the selected groups and hosts. They include every token.

| Training and family | Eligible / all | Reference | New query | Token perplexity | Top-1 accuracy |
|---|---:|---:|---:|---:|---:|
| Narrow entropy, Web | 244 / 33,064 | +7.446 | −0.676 | 228.5401 → 228.5420 | 9.5522% → 9.5518% |
| Narrow entropy, technical | 285 / 34,863 | +9.368 | −0.106 | 239.4148 → 239.4187 | 9.6171% → 9.6172% |
| Log likelihood, Web | 244 / 33,064 | +7.265 | −0.615 | 228.5401 → 228.5421 | 9.5522% → 9.5525% |
| Log likelihood, technical | 285 / 34,863 | +9.853 | −0.032 | 239.4148 → 239.4184 | 9.6171% → 9.6170% |

Both objectives helped the reference. Neither showed reliable gains on a new query. Technical means weight four sites equally. Separate adjusted checks resampled sources and suffix groups. The broader three-host test below had 1,199 eligible positions and 90 with a matching answer. Its [hindsight upper bound](learning-geometry/symmetry/bound/) allowed at most 0.000185 bits per byte saved under the fixed update rule. Pooled token perplexity could fall from 233.950 to about 233.861 at best.

### Do better error matches make predictions better?

[Matched learning curves, methods and proof](learning-geometry/partners/) · [All 32 forecast comparisons](learning-geometry/partners/contrasts.csv) · [All 16 group-inclusion comparisons](learning-geometry/partners/inclusion.csv)

A frozen dot reader supplied the same predictions and states to six paired sets of small projections. We tested log likelihood, error alignment and two widths of a conditional matrix entropy criterion. Each fit used 1,052 rows and 32 updates. No method cleared the prediction rule on both families. All five panels were previously examined.

| Narrow entropy correction | Eligible / total targets | Token perplexity | Top-1 accuracy | Millinats saved per eligible query, adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| Web | 573 / 33,064 | 228.5401 → 228.5389 | 9.5522% → 9.5552% | +0.302 [−1.574, 2.307] |
| Equal mean of four technical sites | 626 / 34,863 | 239.4148 → 239.4201 | 9.6171% → 9.6178% | −1.226 [−3.043, 0.254] |

Perplexity and accuracy include all targets. A separate 48-fit check found that exposure to a matching group helped the model align with an example from the memory bank more than it helped with the new query. This happened under both log and entropy training. No query log-loss gain cleared the rule. The check held out groups with a particular suffix and position. Other examples from the same hosts could remain in fitting.

**Diagnostic · four synthetic forecasts.** [Changing the error kernel width](https://www.raulv.dev/KAM/width.html) reversed the entropy ranking at width 0.54349. The two fixed corrections still saved 0.24436 and 0.17791 nats per forecast. These are calculated examples with known partner answers. [Derivation and checks](learning-geometry/width/entropy/)

### How much does one head gain from reading the previous token?

[Interactive experiment](https://www.raulv.dev/KAM/lag.html) · [Design, code, controls and proofs](learning-geometry/order/) · [All site and seed scores](learning-geometry/order/training/scores.csv)

A two-block dot decoder used the same frequency initialization with and without a fixed log(32) preference in one head for the preceding input. Six paired starts, 216 updates, 1,161,289 training targets per fit. All evaluation panels were previously examined.

| Panel | Targets | Token perplexity | Top-1 accuracy | Bits per byte saved with adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| Web | 33,064 | 228.54 → 227.49 | 9.55% → 9.59% | .002237 [.001525, .002969] |
| Equal mean of four technical sites | 34,863 total | 239.41 → 238.54 | 9.62% → 9.54% | .001788 [.000968, .002587] |

Both means improved across all six starts. The technical mean missed the .002 minimum, so the joint test failed. A projected hinge added less than .00004 BPB over dot on either family. Removing the preference from the current position after training cost .004796 and .004120 BPB. Removing it only from earlier positions had no resolved effect. [Frozen path comparisons](learning-geometry/order/paths/contrasts.csv)

### Can frequency adjustment after training explain the improvement?

[Interactive calibration](https://www.raulv.dev/KAM/bias.html) · [Match two continuations](https://www.raulv.dev/KAM/assignment.html) · [Experiment, arithmetic and Lean proofs](learning-geometry/axis/calibration/) · [All scores](learning-geometry/axis/calibration/scores.csv)

We froze the two-block models at update 216. Each model could adjust the starting odds of its 2,046 tokens using the same 480 fitting hosts and 164 development hosts. After calibration the model initialized with training frequencies retained almost its entire lead. Neither attention mechanism showed a material advantage over the other. These five panels had already been examined.

| Calibrated readers | Usual → frequency BPB | Token PPL | Top-1 | BPB saved [adjusted interval] |
|---|---:|---:|---:|---:|
| Dot, Web | 2.72371 → 2.63022 | 273.99 → 225.98 | 8.14% → 9.59% | 0.09349 [0.08971, 0.09740] |
| Hinge, Web | 2.72369 → 2.63021 | 273.98 → 225.97 | 8.14% → 9.58% | 0.09348 [0.08970, 0.09740] |
| Dot, four sites | 2.78463 → 2.68234 | 293.02 → 237.86 | 8.15% → 9.66% | 0.10228 [0.09876, 0.10586] |
| Hinge, four sites | 2.78458 → 2.68232 | 292.99 → 237.85 | 8.16% → 9.66% | 0.10226 [0.09875, 0.10582] |

Means over six starts. Lower bits per byte (BPB) and token perplexity (PPL) are better. Top-1 is token accuracy. Technical means weight the four project sites equally. Same 67,927 canonical targets in 3,141 windows as below. Intervals use host or publication-day resampling with adjustment for 22 tests. [Calibrated comparisons](learning-geometry/axis/calibration/contrasts.csv)

**How much could a fixed correction ever do?** In a separate diagnostic the ordinary model could see the evaluation answers and the prior-trained model received no correction. The best single vocabulary table shared across all five panels still left a positive gap above .04729 BPB for every start and head. Fitting five separate tables to the answers reversed the sign on the same bytes. These are finite bounds using hindsight. They are excluded from the predictive scores above. [Compare all 84 cases](learning-geometry/axis/calibration/bounds.csv)

**Did the models get better at matching continuations?** On 5,188 matched pairs the ordinary vocabulary intercept cancels. The estimated gains in assigning the two continuations to the right passages remained unresolved on Web and the four-site average. All eight adjusted intervals included zero. [Assignment analysis](learning-geometry/axis/assignment/)

### Does a training-frequency prior help pretraining?

[Experiment and figure](learning-geometry/axis/frequency.md) · [Every site and checkpoint](learning-geometry/axis/prior-scores.csv) · [Paired effects](learning-geometry/axis/prior-contrasts.csv) · [Key-bias theorem](learning-geometry/axis/keys/)

Giving both readers the log frequencies of training tokens in their existing output bias helped after 64 and 216 updates. Shuffling the same values across tokens made both readers worse at the final budget. The nonlinear head showed no practically meaningful advantage. Results below use 36 fits, six paired starts, 3,526,144 training bytes and the same previously examined 201,024 evaluation bytes as the readout study. The prior gets an extra count pass over the full training set. Accuracy is token top-1.

| Model and update 216 panel | Usual BPB → prior | Usual token PPL → prior | Usual accuracy → prior | BPB saved [adjusted interval] |
|---|---:|---:|---:|---:|
| Dot, Web | 2.72833 → 2.63570 | 276.61 → 228.54 | 8.14% → 9.55% | .09263 [.08571, .09758] |
| Hinge, Web | 2.72831 → 2.63568 | 276.60 → 228.53 | 8.15% → 9.55% | .09263 [.08571, .09757] |
| Dot, four sites | 2.78842 → 2.68556 | 295.28 → 239.41 | 8.17% → 9.62% | .10286 [.09914, .10651] |
| Hinge, four sites | 2.78836 → 2.68553 | 295.25 → 239.40 | 8.18% → 9.61% | .10283 [.09911, .10648] |

A strict parameter replay check failed. The functional checks fixed before treatment passed, including unchanged decisions with the original controls. Three top predictions changed and remained incorrect. The four-site average weights each technical site equally. The 24 paired comparisons use host or publication-day resampling.

### Which part of the hidden state changes predictions?

[Interactive chapter](https://www.raulv.dev/KAM/axis.html) · [Mechanism, plot and Lean proofs](learning-geometry/axis/) · [All edits and scores](learning-geometry/axis/component-scores.csv) · [When agreement misleads](learning-geometry/axis/neighbors.md)

A two-block reader first learned a strong common direction and later spread out. By update 216, replacing its coefficient with a constant hurt every panel. A lookup indexed by the last visible token recovered almost the entire point difference. Other coordinates still used the prefix. These are six-start diagnostics on previously examined sources. The projected hinge behaved almost identically to dot.

| Panel | Windows × 64 bytes | Tokens | Dot BPB | Dot token PPL | Top-1 | Hinge BPB | Hinge token PPL | Top-1 | Dot cost of constant | Dot cost of lookup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Web | 1,536 | 33,064 | 2.72833 | 276.61 | 8.14% | 2.72831 | 276.60 | 8.15% | +0.053361 | +0.000064 |
| Godot | 500 | 10,812 | 2.79288 | 307.83 | 8.15% | 2.79283 | 307.81 | 8.16% | +0.042125 | -0.000355 |
| OpenTelemetry | 416 | 9,301 | 2.84852 | 284.81 | 8.08% | 2.84846 | 284.77 | 8.09% | +0.041507 | -0.000265 |
| Electron | 283 | 6,230 | 2.85656 | 316.19 | 7.99% | 2.85650 | 316.15 | 8.00% | +0.039739 | +0.000251 |
| CCOS | 406 | 8,520 | 2.65571 | 274.24 | 8.44% | 2.65565 | 274.21 | 8.45% | +0.058528 | -0.000096 |

All canonical token positions, one anchor byte. BPB is bits per target byte, PPL is geometric mean token perplexity. The last two columns give changes in BPB against the intact dot model at 216. A positive cost means worse. The lookup cost was +.000064 [−.000561, .000721] on Web and −.000116 [−.000763, .000491] on the four-site mean. The intervals account for all 30 component comparisons. No equivalence margin was tested.

A separate test covered 4,078 of 25,128 next-byte probes with matches on at least three fitting hosts. Hidden-state weighting raised single-vote agreement by .59 and .68 percentage points on Web and the technical mean. It **worsened** the corresponding squared probability errors by .00539 and .00542. No clear additional text prediction gain over visible cues. Both basic and entropy-based forecast blends beat a constant with the same mean neural share on all five panels. [Control scores and uncertainty](learning-geometry/axis/blend/contrasts.csv)

### Can a weaker model make a stronger forecast better?

[Interactive lesson](../demo/trust.html) · [Figure, protocol and Lean proofs](learning-geometry/trust/README.md) · [All 20 comparisons](learning-geometry/trust/contrasts.csv)

Six small dot models made next-byte predictions on two previously unseen project sites. We froze the readers, tokenizer and mixing rules before scoring. Cells show **bits per sampled byte / top-one accuracy**. Lower bits are better. Each scored position counts once across starts.

| Source | Predictions | Neural alone | Smoothed counts and frequencies | Basic blend | Quadratic blend | Entropy blend |
|---|---:|---:|---:|---:|---:|---:|
| Electron | 2,264 | 2.76291 / 48.23% | 2.24526 / 56.54% | 2.23131 / 56.63% | 2.23026 / 56.63% | **2.22963** / 56.46% |
| Creative Commons Open Source | 3,248 | 2.54638 / 49.78% | 2.12579 / 57.20% | 2.10652 / 57.55% | 2.10418 / 57.57% | **2.10273** / 57.60% |

**What transferred.** Adding a neural correction using the entropy blend reduced surprise against the smoother on both sites. Savings were 15.62 [1.92, 30.44] and 23.06 [9.48, 39.78] bits per 1,000 probes, respectively. Replacing earlier text while keeping the first byte and final five bytes fixed cost the trained model more than a token-frequency reader on both matched subsets.

**What remains open.** Only on Creative Commons did the entropy and quadratic features each show a clear improvement over basic cues. The two families were indistinguishable within uncertainty on both sites. The table shows selected controls. The alignment rule had a slightly lower mean loss on Creative Commons. Intervals resample publication days and adjust across 20 comparisons. These are short-prefix forecasts with a dot reader. The test cannot establish improved full-text pretraining or a KAM advantage.


### When does a word fragment change the next-byte forecast?

[Interactive lab](../demo/bytes.html) · [Methods, code and Lean proofs](learning-geometry/bytes/README.md) · [Readout comparisons](learning-geometry/bytes/readout-contrasts.csv) · [Count comparisons](learning-geometry/bytes/count-contrasts.csv)

The same small dot model can give very different next-byte forecasts depending on whether it considers unfinished tokens. We used the tokenizer that can join a leading space, six starts and eight probes per 64-byte window. Each cell reports **bits per probed byte / accuracy**. Lower bits and higher accuracy are better.

| Previously examined text | Probes | Assume a boundary | Allow unfinished tokens | Witten–Bell byte counts |
|---|---:|---:|---:|---:|
| Web | 12,288 | 4.524 / 20.15% | 2.660 / 47.96% | **2.251 / 56.43%** |
| Godot | 4,000 | 4.543 / 20.23% | 2.748 / 47.60% | **2.523 / 55.50%** |
| OpenTelemetry | 3,328 | 4.591 / 19.30% | 2.813 / 46.92% | **2.536 / 55.74%** |

The correction helped most when later text changed the tokenization of the visible prefix. It cost log loss when that encoding stayed intact. We used later text only to diagnose the difference. The correction uses extra computation with frozen weights. The count model used the same training text and a different storage budget. It led on all three sources.

Across 36 fits, none of the projected-hinge versus dot or temperature comparisons cleared the 0.002 bit per byte requirement for whole-passage encoding. [Tokenizer comparisons](learning-geometry/bytes/tokenizer-contrasts.csv) and [all prefix scores](learning-geometry/bytes/forecast.csv) cover both ways of handling whitespace.


### Can an objective help by changing confidence alone?

[Interactive lesson](../demo/confidence.html) · [Worked derivation and proof](learning-geometry/calibration/README.md) · [All comparisons](learning-geometry/calibration/contrasts.csv)

A logistic reader estimated whether a supplied earlier token would repeat. We compared binary cross-entropy with the same objective plus a Gaussian correntropy term. Six paired masks flipped fitting labels with probability 20%. Each reader fitted its own log-odds multiplier on 3,021 separate clean Web examples. Evaluation used previously examined panels and clean labels. Positive differences favor correntropy.

| Evaluation | Decisions | Raw savings | Both calibrated |
|---|---:|---:|---:|
| Web | 1,728 | +2.959 [2.085, 3.785] | −0.009 [−0.178, 0.164] |
| Godot | 459 | +2.097 [0.343, 3.722] | −0.303 [−0.641, 0.019] |
| OpenTelemetry | 560 | +4.388 [2.976, 5.658] | +0.218 [−0.050, 0.493] |

Savings are millinats per copy decision. Paired 95% intervals resample hosts or publication dates and adjust for 24 contrasts. Every calibrated upper bound fell below the target of one millinat. This diagnostic tests a learning objective on a supplied candidate. It does not measure retrieval or establish a backbone advantage.

### Can the prefix predict which bend helps?

[Interactive two-bend lesson](../demo/attention-splines.html) · [Worked example, proof and tables](learning-geometry/attention-shape/splines.md)

A frozen decoder received a new controller that could adjust one bend in each head from the prefix. A second controller adjusted temperature using the same 59 inputs and 360 coefficients. Both trained on 512 Web windows previously seen by the decoder. Both tests used the same six starts and 64 targets per window. The single-bend controller did worse than adaptive temperature on both publishers. Its difference from separately trained dot attention was unresolved.

| Publisher | Targets per start | Perplexity, dot / bend / temperature | Bend vs dot | Bend vs temperature |
|---|---:|---:|---:|---:|
| Godot Engine | 32,000 | 62.2821 / 62.2823 / 62.2781 | −0.0038 [−0.0295, +0.0221] | −0.0680 [−0.0880, −0.0470] |
| OpenTelemetry | 26,624 | 73.9308 / 73.9307 / 73.9244 | +0.0010 [−0.0269, +0.0289] | −0.0860 [−0.1121, −0.0575] |

Differences are millinats saved per target. Positive favors the bend. Paired publication-day intervals adjust for eight comparisons and condition on six fits. None met the full decision rule for benefit or harm. The [spline study](learning-geometry/attention-shape/splines.md) measured local derivatives on training windows. Multiple bends have no publisher score here.

### Does a new shape for attention improve prediction?

[Interactive shape lesson](../demo/attention-shape.html) · [Moving parts](../demo/attention-partners.html) · [Matched changes](../demo/attention-dose.html) · [Study, derivation and aggregate tables](learning-geometry/attention-shape/README.md)

Each of the six starts used 1,048,576 Web training targets in a 261,246-parameter dot decoder. Four variants added six trainable numbers apiece. A projected hinge removes the direction that locally acts like a temperature change. Positive savings below mean the projected hinge predicted better. Each publisher was new to this comparison. All six starts shared the same target positions.

| Publisher | Dates | Targets per start | Perplexity, dot / projected hinge | Hinge vs dot, millinats saved [adjusted interval] | Hinge vs learned temperature |
|---|---:|---:|---:|---:|---:|
| Node.js | 84 | 18,880 | 67.9065 / 67.9105 | −0.059 [−0.091, −0.027] | +0.709 [0.535, 0.876] |
| Apache Arrow | 104 | 25,536 | 76.4618 / 76.4668 | −0.066 [−0.098, −0.034] | +0.776 [0.638, 0.910] |

The hinge recovered most of the temperature deficit. Plain dot still had the lowest mean loss. No primary effect reached the required five millinats. Intervals use 50,000 paired publication-day draws with a Bonferroni adjustment over four comparisons, conditional on the six starts. This was a publisher shift inside technical prose. We did not hold out a future time period.

In a separate experiment on previously examined React and Tidyverse text, copying the entire first attention sublayer increased the mean cost of copying queries and keys alone in both directions on both sites. Keeping the donor’s values and output map together with its normalization failed the rescue criterion.

### Phone to watch prediction on new wearers

[WISDM study and implementation](learning-geometry/watch/README.md) · [Source checks](learning-geometry/watch/Source.md) · [CPU audit](learning-geometry/watch/Audit.md) · [Course example](../demo/results.html#count-motion). Predict the next acceleration change among 16 bins. The combined model starts with watch transition counts over four symbols and adjusts them with frozen phone scores centered on the latest symbol. Two separate wearers supplied all watch calibration data. Each of three starts scored 182,208 targets from 45 other wearers.

| WISDM forecast | Perplexity ↓ | Top-one accuracy ↑ | Millinats saved by combined model [adjusted interval] |
|---|---:|---:|---:|
| Combined model | **10.54** | **17.91%** | Reference |
| Four-symbol counts | 11.33 | 16.86% | 72.57 [69.13, 76.24] |
| Globally calibrated phone model | 11.17 | 16.36% | 58.25 [50.62, 66.67] |
| One-symbol counts and centering | 10.72 | 17.26% | 17.09 [14.86, 19.39] |
| Four-symbol counts and centering | 11.20 | 16.87% | 61.52 [58.79, 64.42] |
| Four-symbol counts with uncentered scores | 10.97 | 17.41% | 40.12 [35.88, 44.36] |

All five comparisons favored the combined model for every test wearer at each start. The 95% intervals resample wearers, adjusting separately for three primary and two secondary tests. This confirms the prediction rule for one new sensor and a frozen dot model. The study gives no evidence that KAM outperforms dot attention.

### How much motion history helps?

[Count controls](learning-geometry/motion-counts/README.md) · [Centering study](learning-geometry/motion-depth/README.md). On these five previously examined panels, calibration selected a count depth of two or four symbols. Centering on just the latest symbol with those longer counts was an exploratory choice before the WISDM test. All scores below are perplexities. Lower is better.

| Sensor | Wearers / targets per start | Calibrated phone model | Selected counts | Center at count depth | Center at one symbol |
|---|---:|---:|---:|---:|---:|
| HAR70+ | 16 / 89,584 | 8.25 | 6.46 | 6.45 | **6.29** |
| MotionSense | 22 / 135,168 | 8.84 | 8.52 | 8.33 | **8.13** |
| MHEALTH | 8 / 111,960 | 12.41 | 11.81 | 11.71 | **11.45** |
| Daily and Sports | 6 / 53,760 | 9.62 | 8.99 | 8.77 | **8.69** |
| Original phone | 6 / 8,168 | **7.38** | 8.65 | 8.19 | 7.76 |

The one-symbol centering rule lost to the calibrated model on all six original phone wearers. The planned depth-matched rule passed both comparisons only on MotionSense and Daily and Sports.

### Short-term memory on two new publishers

[Study and sensitivity checks](learning-geometry/memory-blogs/README.md) · [Course example](../demo/results.html#memory-blogs). Three frozen dot decoders used the original two-symbol cache without retuning. Half uses half the calibrated weight. Online starts at half and updates the weight using earlier predictions in each 64-target passage. Lower perplexity is better.

| Source | Dates / targets per start | Plain PPL | Fixed PPL | Half PPL | Online PPL | Online savings over half, millinats [adjusted interval] |
|---|---:|---:|---:|---:|---:|---:|
| Elixir | 62 / 28,672 | 65.25 | 60.13 | 60.02 | **59.89** | 2.13 [0.69, 3.67] |
| Jekyll | 77 / 16,704 | 81.76 | 76.13 | 75.77 | **75.73** | 0.48 [−1.98, 3.04] |

Both fixed weights beat plain decoding on both sources. Online weighting cut total harm on losing passage and start pairs by 70.0% and 72.1%. Only Elixir cleared the two-millinat rule for online updating over half. The intervals resample publication dates. These gains concern inference on technical prose.

### Replacing local transition rates

[Method and controls](learning-geometry/local-transition/README.md) · [Frozen phone test](learning-geometry/local-transition/confirmation/README.md) · [History length](learning-geometry/local-transition/history/README.md) · [Interactive example](../demo/results.html#local-transition). Perplexity uses equal participant weights and three paired starts. Each model has separate calibration participants. The table counts the next symbol given the latest. The correction adds neural scores after removing their average at that latest symbol.

| Source | Test people | Targets per start | Original student PPL | Table PPL | Corrected PPL | Original → corrected accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MotionSense, independent | 22 | 135,168 | 8.84 | 9.28 | **8.45** | 22.09 → 22.46% |
| HAR70+, development | 16 | 89,584 | 8.25 | 7.70 | **7.19** | 29.97 → 33.82% |
| MHEALTH, development | 8 | 111,960 | 12.41 | 12.31 | **11.65** | 16.23 → 18.36% |
| Daily and Sports, development | 6 | 53,760 | 9.62 | 9.89 | **9.04** | 21.87 → 23.59% |
| Original phone, development | 6 | 8,168 | **7.38** | 9.08 | 7.79 | 26.43 → 25.96% |

On MotionSense, the centered forecast saved 45.54 [34.76, 55.26] millinats per target over the original globally calibrated student and 20.28 [15.92, 24.30] over probability mixing. The original phone reversal limits transfer. Both radial and dot models benefit on MotionSense. The data support supervised calibration for this source shift, with no general attention or pretraining win.

### Teacher information on HAR70+

[Study, trajectory and Lean proofs](learning-geometry/teacher-information/README.md). On the initial HAR70+ test, the student trained with all teacher probabilities reached 8.25 perplexity. Permuting alternatives while preserving entropy and target confidence gave 10.37. Borrowing their order from a similar example gave 8.22. Adjacent pairs gave 8.18 and adjacent fours 8.82. The primary test for needing the precise order failed. These results preceded the transition correction, for which HAR70+ was already open.

### Teaching a split model on intact histories

[Study](learning-geometry/student/README.md) · [Four-point geometry and proof](learning-geometry/trained-control/Projection.md). At update 128 the student trained on joint dot probabilities recovered more than half the reconstruction deficit on both external sensors. It missed the secondary rule of a five-millinat gain over learning from a split teacher on Sports. Calibrated NLL in nats, same participants and starts as the trained controls below. Teacher training adds compute.

| Sensor | Split learned from labels | Split learned from joint | Split learned from split |
|---|---:|---:|---:|
| MHEALTH | 2.5209 | 2.5183 | 2.5240 |
| Daily and Sports | 2.2681 | 2.2639 | 2.2688 |
| Phone | 1.9947 | 1.9989 | 1.9999 |

### How often memory hurts

[Concentration](learning-geometry/memory-coverage/README.md) · [Bayesian update and uncertainty](learning-geometry/memory-online/README.md). The same frozen prose models and three starts as below. Online weighting reduced total harm on losing seed-window pairs by about 70%. The extra gain over a static half weight missed the two-millinat rule on both publishers.

| Publisher | Targets | Worse windows, fixed and online | Plain PPL | Fixed PPL | Half weight PPL | Online PPL |
|---|---:|---:|---:|---:|---:|---:|
| APNIC | 36,800 | 345 / 575 | 69.72 | 67.01 | 66.64 | 66.56 |
| DataCite | 20,480 | 193 / 320 | 79.07 | 76.06 | 75.55 | 75.50 |

### When a simpler model learns the same task

[Study and learning curves](learning-geometry/trained-control/README.md) · [Interaction proof](learning-geometry/trained-control/Theory.md) · [Interactive example](../demo/results.html#trained-control). At 128 updates, trained joint dot beats its own additive reconstruction on both external sensors. Training the additive model directly changes the conclusion. Positive savings favor joint. Calibrated NLL in nats, equal participant weights, three paired starts. Reused panels.

| Source | People / targets per start | Joint NLL | Trained additive NLL | Joint savings vs reconstruction, 8 references (millinats) | Joint savings vs trained additive (millinats) |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 8 / 111,960 | 2.5234 | 2.5209 | +23.45 | −2.49 |
| Daily and Sports | 6 / 53,760 | 2.2644 | 2.2681 | +23.11 | +3.69 |
| Phone | 6 / 8,168 | 1.9744 | 1.9947 | +46.66 | +20.25 |

Neither joint processing nor the radial score change met the five-millinat transfer rule on both external datasets. The architectures match parameter counts and targets. Their compute differs.

### Frozen decoder with two-symbol memory

[Full results and controls](learning-geometry/prose-memory/README.md) · [Course figure](../demo/results.html#prose-memory). One mix weight per model fitted on separate calibration data. Perplexity and top-one accuracy on all targets across three frozen starts. The shuffled control preserves the visible payloads and breaks the association with their cues. Positive savings favor the cache over plain decoding.

| Source | Dates / targets per start | Plain → cache PPL | Plain → cache top one | Saved millinats | Shuffled savings |
|---|---:|---:|---:|---:|---:|
| APNIC | 44 / 36,800 | 69.72 → 67.01 | 34.58 → 35.41% | +39.68 | −37.32 |
| DataCite | 31 / 20,480 | 79.07 → 76.06 | 32.95 → 33.71% | +38.92 | −38.82 |

This is a gain from explicit memory during inference on previously examined publishers. The two-symbol method led on average. Differences from a calibrated one-symbol cache and a learned count spline were inconclusive on at least one source each.

### Motion forecasts across sensors

[Study, interventions and proofs](learning-geometry/motion-context/README.md) · [Course exercise](../demo/results.html#motion-context). Mean next-symbol loss in nats after fitting confidence and class offsets on separate people. Both dot models see nine symbols at test time. Lower is better.

| Source | People | Targets per start | Transition table | Short training context | Long training context |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 8 | 111,960 | 2.5098 | 2.5203 | 2.5017 |
| Daily and Sports | 6 | 53,760 | 2.2912 | 2.2658 | 2.2449 |
| Phone HAR | 6 | 8,168 | 2.2064 | 1.9776 | 2.0152 |

Longer training context helped on both external sensors and hurt on held phone users. The test for stronger reliance on history failed. In the separate MHEALTH test without score calibration, a phone-trained spline correction raised perplexity from 16.19 to 17.81.

### Repeated evidence in software documentation

[Read the comparison](learning-geometry/memory-odds/README.md) · [Explore the probability correction](https://www.raulv.dev/KAM/results.html#memory-odds). Perplexity on 64 next-token targets per file, averaged in log space across three frozen dot models.

| Library | Files | Plain | Count spline | Fixed probability cache |
|---|---:|---:|---:|---:|
| Python stdlib |457|152.45|96.60|90.60|
| PyTorch |1,115|167.72|93.36|85.27|
| NumPy |107|177.24|90.55|83.59|
| SymPy |578|213.15|104.36|93.81|

The fixed cache beat the spline in both initial libraries. On the two follow-up libraries the adaptive gate failed to establish a reliable advantage. These are inference comparisons.

### Smartphone motion and symmetry

[Recorded motion study](learning-geometry/motion-symmetry/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#motion-symmetry). UCI HAR next-bin prediction on nine held-out participants, 94,400 targets per fit, equal participant weighting.

| Frozen separate memory | Trained table | Original dot | Reversal training | Cyclic training |
|---:|---:|---:|---:|---:|
| 13.64 | 9.01 | 7.66 | 7.83 | 9.17 |

Lower perplexity is better. Direct transfer failed. Neural training results are exploratory on the same participants.

### Memory in a small dot decoder

[27 fits and controls](learning-geometry/neural-counts/README.md) on previously examined panels. Perplexity uses equal panel weights in log space across three paired starts.

| Text | Targets per fit | Dot | Log count | Learned gate | Split gate | Split donor |
|---|---:|---:|---:|---:|---:|---:|
| Web and science | 98,304 | 104.18 | 94.83 | 95.46 | 94.57 | 94.58 |
| Software docs | 43,840 | 75.60 | 60.47 | 62.14 | 61.38 | 61.31 |

Separating first and later matches helped the gate. Neither gate established an advantage over its unrelated-passage control.

### Repeated symbols in a standalone memory reader

[Report and code](learning-geometry/exit-cost/README.md) · [Aggregate CSV](learning-geometry/exit-cost/capscores.csv) · [Interactive lesson](https://www.raulv.dev/KAM/results.html#exit-cost)

All 554,560 predictions use a 2,046-symbol vocabulary. Lower perplexity is better within each panel. WB1 is the interpolated count baseline. Capping the memory correction helped on documentation. PubMed crossed the harm tolerance, so the overall test failed. Intervals resample hosts, documents or files with a 14-test adjustment. This evaluates a count-based memory reader independently of the neural checkpoints.

|Additional panel|Groups|Targets|WB1 PPL|Uncapped PPL|Capped PPL|Savings vs uncapped, millinats per target|
|---|---:|---:|---:|---:|---:|---:|
|C4|384|98,304|103.36|101.79|101.60|1.95 [−0.10, 9.75]|
|FineWeb-Edu|384|98,304|106.47|104.57|104.58|−0.03 [−0.09, 0.03]|
|PubMed|384|98,304|84.33|81.94|81.97|−0.36 [−1.68, 0.77]|
|arXiv|384|98,304|74.48|72.56|72.53|0.33 [−0.57, 1.31]|
|SciPy|301|63,360|54.90|59.30|50.92|152.24 [117.72, 190.54]|
|scikit-learn|207|44,928|62.26|64.10|57.59|107.03 [73.77, 146.32]|
|pandas|177|53,056|49.17|56.37|45.44|215.58 [168.49, 267.61]|

### Does the nonlinear part of the query help?

[Follow the query](learning-geometry/query-path/) · [Interactive comparison](https://www.raulv.dev/KAM/results.html#query-path). Across 24 small adapted decoders, restoring the learned nonlinear remainder moved output probabilities 2.87–5.49× as far as equal-length random rotations by mean KL. Random inputs passed through the learned output matrix narrowed that ratio to 1.08–1.14×. Savings versus a cross-project affine approximation were −0.143 and +0.074 millinats per target on Swift, then −1.295 and +0.447 on Julia, in Reuters and BillSum start order. All four adjusted intervals included zero. Previously opened panels, 128 and 56 windows respectively, 150 targets each.

### How much of a vocabulary shift should we undo?

[Full decoder and verified loss identity](learning-geometry/score-geometry/) · Subtracting the average score change improved six means over ordinary adaptation, with five adjusted intervals above zero. BillSum → Swift remained unresolved. On that comparison, perplexity was 334.96 initially, 360.77 after adaptation and 357.96 after correction. The same previously opened collections were scored at 150 targets per window.

### Can we keep the useful part of specialization?

[Swift and Julia replication](learning-geometry/credit-replica/) · Removing the average score change lowered perplexity by 0.25–0.85% relative to ordinary adaptation across eight comparisons. Both heads retained more than 75% of their gains on news and legislative summaries. A simpler scale adjustment won on Swift. No clear spline advantage. The 184 new windows each contribute 149 targets.

### Can we predict the effect on new text?

[Forecasts and fresh results](learning-geometry/credit-forecast/) · 384 new windows across Reuters, ICML 2024 and The R Journal, 149 targets each. The sign held on all five available comparisons for both heads. The six-comparison test remains incomplete because fewer than 128 unused federal bills qualified. The spline's mean absolute forecast error on the available comparisons fell from 2.97 to 1.18 millinats per target using the new text's surprise frequencies. The count blend led on perplexity and top-one accuracy throughout.

### Why did surprise weighting help on outside text?

[Count-based credit](learning-geometry/credit-composition/) · Weighting by bigram surprise saved 7.93–12.10 millinats per target vs ordinary adaptation in eight outside comparisons. Reweighting those evaluations to source surprise frequencies left four negative and four unresolved estimates. Reuters itself lost ground. Shared publishers, previously opened panels, 149 predictions per window.

### Which tokens should get extra training weight?

[Credit assignment](learning-geometry/credit-ranking/) · Across four outside comparisons the spline saved 8.67–11.92 millinats per target by prioritizing decoder errors over random priority with identical weights. Against ordinary training only two outside intervals excluded zero, and Reuters lost 2.85 millinats on its own text. No promotion. Opened panels, 149 targets per window, three paired starts.

### Can a small head learn the table's choices?

[Learned two-token queries](learning-geometry/learned-addresses/) · Full passage evaluation on 38,400 targets per source. Frozen / taught additive blend / taught spline blend / full count blend perplexities were Reuters 36.22 / 35.99 / 35.81 / 22.96 and BillSum 35.31 / 34.28 / 34.13 / 21.88. Spline beat additive in the blend on both source panels, but lost in all four outside comparisons by point estimate. The full decision rule failed.

### Does a count table help because of its confidence or its token choices?

[Separate document references](learning-geometry/continuation-identity/) · Repeated isolated two-token prefixes only. On 69,904 Reuters and 1,598,638 BillSum document-prefix observations, equal-blend macro perplexity was 68.58 and 54.61. Relabeling probabilities involving observed continuations preserved table entropy and raised perplexity to 191.72 and 100.48. Confidence calibration alone gave no clear improvement over a scalar. These are conditional diagnostics with an extra table.

### Does distance reveal uncertainty?

[Controlled assignments and natural pairs](learning-geometry/uncertainty-distance/) · Dot attention reached the controlled task's 75% ceiling. Distance from the group center ranked predictable cases above mixed cases 99.3% of the time in training. The analogous ranking on naturally occurring pairs was 50.6% and 50.5% on the two training mixtures. No spline advantage.

### When does learning the mixture hurt?

[Routing by pair frequency](learning-geometry/support-routing/) · Same 88 opened articles. The spline gate raised perplexity from 271.39 to 283.51 and 304.54 to 312.32 versus equal weights. Exploratory within-group centering reached 269.45 and 303.49. The linear control nearly matched it. Neither decision rule passed in full.

### Do short counts transfer to a new publisher?

[The Carpentries](learning-geometry/carp-count/) · 88 articles, 13,200 targets. Decoder / counts / equal blend perplexities were 449.52 / 509.39 / 271.39 after the Reuters mixture and 481.44 / 575.20 / 304.54 after BillSum. All 12 adjusted loss comparisons favored the blend. Counts alone led on first guesses. The table adds memory. No spline advantage established.

### What does a short count table add?

[Fixed 50/50 probability blend](learning-geometry/short-count-blend/) · On the same opened crossover panels, perplexity fell from 32.31 to 19.73 on matched Reuters and from 15.03 to 10.62 on matched BillSum. Depth-two counts alone scored 24.20 and 12.64. The blend beat both ingredients under both source shifts as well. Extra storage, frozen decoders and separate count lookup. No demonstrated spline advantage.

### Does a weight swap reveal which collection a model learned from?

[Exposure crossover](learning-geometry/training-crossover/) · [Architecture scores](learning-geometry/training-crossover/aggregate.csv) · [Geometry](learning-geometry/operator-traces/). Twelve small decoders, three paired starts, 76,800 next-token predictions per evaluation collection per fit. Each mixture also contains ACL abstracts. Both temporary branches were off for the final 256 updates. Perplexity uses mean loss across starts and architectures.

| Evaluation | Added training collection | Perplexity | Top-one accuracy |
|---|---|---:|---:|
| Reuters | Reuters | 32.31 | 27.59% |
| Reuters | BillSum | 259.40 | 7.00% |
| BillSum | Reuters | 2737.65 | 5.08% |
| BillSum | BillSum | 15.03 | 49.40% |

Exposure improved prediction on both previously examined panels. The interaction test passed only for Reuters. No general spline advantage.

### Can a temporary spline teach a better dot decoder?

[Training and transplant controls](learning-geometry/weight-swaps/) · 207,000 ordinary targets per start, three starts, four equally weighted sources. After removing both auxiliary branches halfway through training, temporary spline cost 0.105 millinats [−0.087, 0.305] vs plain dot and 0.263 [0.059, 0.467] vs temporary linear. The Reuters transplant penalty was similar across three model pairs when calibrated on training text. Previously opened panels.

### Which part of the prediction improves?

[Class and token choice](learning-geometry/punctuation/) · 207,000 targets per fit on four previously examined sources, three starts. Using active punctuation probabilities with disabled within-class predictions saved 0.108 millinats [0.029, 0.175] versus disabled and 0.636 [0.130, 1.116] versus active, weighting each source equally. Both fell short of the one-millinat minimum. Two forward passes.

### Does a learned query bend help?

[Paired removal study](learning-geometry/bend-removal/) · 2,031 PNNL punctuation positions across 728 title families, three starts × three orders. Mean next-token NLL in nats was 5.77128 for dot, 5.77105 for learned spline and 5.76774 with trained bends disabled. The spline advantage over dot was unresolved. Removing the bends saved 3.309 millinats [2.335, 4.305] over native spline in the exploratory comparison. Previously opened panel, intervals conditional on fits.

Across 207,000 ordinary targets per fit, removal vs native saved 1.39 millinats on Europe PMC and 2.62 on Kubernetes, cost 1.19 on Reuters and was unresolved on BillSum. [Paired contrasts](learning-geometry/bend-removal/contrast.csv) across three diagonal runs.

### What changed forecasts more, initialization or example order?

On 2,031 technical report prefixes, changing only starting weights produced 76.58 millinats of Jensen–Shannon divergence and changing only example order produced 10.36. The paired difference was 66.22 [62.34, 70.59] conditional on nine dot-attention runs. Initial weights explained 88.0% of final variation in square-root probabilities, yet only 1.78% of the between-start variation lay in the original plane. [Controlled experiment and limits](learning-geometry/starting-weights/)


### When do two forecasts beat one?

After punctuation on PNNL technical reports, blending the decoder with forecasts from matching training prefixes saved 3.73 millinats per eligible event for dot and 3.77 for spline. Both adjusted intervals included zero. Matching four pieces beat matching just the last piece. Only 173 of 2,031 events had matches. [Score breakdown and proof](learning-geometry/forecast-pooling/)


### When does a table improve next-token prediction?

On 187 BillSum works, a table for the probability of continuing a run cut dot perplexity from 43.84 to 42.07 and spline perplexity from 43.80 to 42.03. Spaces supplied about 79% of the savings. On 114 Reuters works the intervals included zero. Calibration worsened on average in all four cells. Digit probes failed to establish a learned advantage over the table or untrained states. [Scores, controls and formal identities](learning-geometry/continuation/)


### What happens when we change direction and length separately?

Each change alone raised mean prediction loss on all eight model and sample combinations. Together they reduced it on all eight. On Reuters, dot perplexity went from 38.84 to 39.53 with direction alone, 39.00 with length alone and 38.49 with both. Seven of eight adjusted interaction intervals excluded zero. Neither factor dominated consistently across shifted sources. Three starts on previously examined panels. [Perplexities, adjusted intervals and audit](learning-geometry/step-parts/)


### Did changing the optimizer help both attention models?

The relative query and key update lowered log loss on all four previously examined panels in each of three paired starts for both architectures. Mean savings for dot and spline respectively were 4.13 and 4.28 millinats on Europe PMC, 5.61 and 6.49 on Kubernetes, 8.97 and 8.35 on Reuters, and 11.85 and 12.45 on BillSum. The shifted-source rule failed and the architecture interaction was unresolved. [Perplexity, controls, intervals and Lean proofs](learning-geometry/relative-step/)

### Do exact training matches explain the familiar-source benefit?

After excluding 20-token matches, the intact correction saved 1.140 millinats per token versus trained dot on 425 Reuters windows and 1.661 on 218 BillSum windows. Removing the correction raised loss versus intact in all 16 paired starts on both samples. [Exploratory intervals, filter sensitivity and limitations](learning-geometry/span-check/)

### What happens if we train with a learned query correction and remove it at evaluation?

| Perplexity ↓ | Trained dot | Joint training | Joint training, correction off |
|---|---:|---:|---:|
| Reuters | 38.696 | 38.649 | 38.792 |
| BillSum | 17.144 | 17.117 | 17.203 |
| Europe PMC | 255.297 | 255.199 | 254.680 |
| Kubernetes | 410.729 | 410.880 | 409.193 |

All 16 paired starts showed lower loss with the correction removed versus dot on both external samples and higher loss on familiar text. This exploratory comparison reuses opened samples. [Intervals, evidence and limits](learning-geometry/window-shift/) · [Try the passage choices](https://www.raulv.dev/KAM/results.html#window-shift)

### Do both models prefer the query weights they trained with?

Reciprocal preference passed 8/8 Reuters, 6/8 BillSum, 0/8 Europe PMC and 0/8 Kubernetes comparisons. On Kubernetes both models preferred the replacement in all four first-layer tests. Across these four opened samples the original model’s switching cost fell by 3.777 millinats per target from familiar to external text in an exploratory comparison. The edited model’s change was unresolved. [Perplexities, scores and proof](learning-geometry/reciprocal/) · [Try the three-word example](https://www.raulv.dev/KAM/results.html#reciprocal)

### Does a query correction belong to one layer?

On BillSum with random perpendicular features, unchanged playback gave 17.1194 perplexity. First-layer borrowing gave 17.1337 and within-layer shuffling gave 17.1336. No extra borrowing cost cleared the direct test in 16 comparisons. In an exploratory follow-up, restoring the original readouts after training with replacements raised loss in 32 of 32 comparisons, 30 passing the adjusted rule. Four previously examined samples, two orientations, 16 paired starts. [Full metrics and limits](learning-geometry/layer-placement/) · [Interactive geometry](https://www.raulv.dev/KAM/results.html#layer-placement)

### Do opposing loss changes extend to alternative words?

With detached replay at update 512, the two changes canceled 29.5% of combined squared displacement on Reuters, 24.3% on BillSum, 17.3% on Europe PMC and 11.5% on Kubernetes. This geometry diagnostic pairs independent starts and removes the scale and observed-token directions. It measures neither accuracy nor perplexity. Both orientations passed all four adjusted direction checks. [Scores and definitions](learning-geometry/fisher-offset/) · [Explore a five-word example](https://www.raulv.dev/KAM/results.html#fisher-offset)

### Is the extra gradient necessary for the offset?

Replaying a recorded query correction with its extra derivative blocked and its weights excluded from clipping preserved the opposing changes in 8/8 comparisons. That diagnostic depends on a donor model. The following models train without one. Perplexity uses 16 paired starts with random perpendicular directions at 512 updates.

| Training | Reuters | BillSum | Europe PMC | Kubernetes |
|---|---:|---:|---:|---:|
| Dot | 38.696 | 17.144 | 255.297 | 410.729 |
| Ordinary correction | 38.650 | 17.117 | 255.207 | 410.884 |
| Block extra query gradient | 38.663 | 17.120 | 255.239 | 410.849 |

Neither correction established a gain over dot on the two external samples. [All trials and comparisons](learning-geometry/gradient-coupling/) · [Interactive example](https://www.raulv.dev/KAM/results.html#gradient-coupling)

### What happens if the bend learns separately?

Perplexity after 512 updates, random perpendicular axes, 16 paired starts. Lower is better. All samples previously examined.

| Model | Reuters | BillSum | Europe PMC | Kubernetes |
|---|---:|---:|---:|---:|
| Dot | 38.696 | 17.144 | 255.297 | 410.729 |
| Full correction | 38.650 | 17.117 | 255.207 | 410.884 |
| Bend only | 38.674 | 17.138 | 255.239 | 410.764 |

The full model beat dot on the two familiar samples in both orientations. No external training comparison cleared the adjusted rule. [All comparisons and calibration metrics](learning-geometry/query-onset/) · [Switch components at five checkpoints](https://www.raulv.dev/KAM/results.html#query-onset)

### Can independently trained models share a query correction?

Across 16 paired starts, changing the initial backbone hurt transfer under both orders in 8/8 familiar comparisons. On Kubernetes it improved on the intact model in 4/4, but turning off the correction also helped in 4/4. No different-backbone donor reliably beat zero on any panel. These are interventions on previously examined samples. [All 320 contrasts and perplexities](learning-geometry/readout-factor/) · [Visual explanation](https://www.raulv.dev/KAM/results.html#readout-factor)

### Can learned directions guide weight transfer?

Matching two input lines before transplanting their output weights improved local response similarity in 128/128 paired checks. It beat index, reversed and shuffled assignments in 5/8 familiar and 0/8 external comparisons. Only 3/8 familiar cases additionally beat tying the two columns. No practical interchangeability claim. [Curves and prediction controls](learning-geometry/readout-matching/)


### Can confidence alone reproduce the length reset?

Even with one positive multiplier per position, the full edit beat the confidence-only copy in 6/8 external comparisons. The broad criterion failed. On Kubernetes the reset lowered log loss by 0.2297 millinats per token but rescued 67 guesses and spoiled 74 across repeated evaluations. [Scores, controls and proof](learning-geometry/prefix-confidence/)


### Does the length reset survive calibration?

The same replayed models gave 0/8 reliable external reset wins with separate temperatures fitted on training labels, 8/8 with separate fits on book labels, and 6/8 sharing the book multiplier. The broad test failed. Top-choice accuracy moved by less than 0.003 percentage points on every panel averaged across variants. [Scores, controls and proofs](learning-geometry/length-calibration/)


### Did the learned angle help?

Keeping the two input directions perpendicular stayed inside the ±0.1 millinat tolerance in 16/16 comparisons. Length received 79.2% of the small projection training gain on Reuters and 79.6% on BillSum. Restoring the starting lengths after training improved 7/8 comparisons on the opened external samples. [Scores, intervention and attribution](learning-geometry/rotation/)


### Did the offset help once learned?

On the four opened text samples, 79.0% of the attention change at step 512 remained after the best shared key correction. A row shuffle left 83.2%. Deleting the offset improved Europe PMC by 0.0318–0.0376 millinats per token in four of four variants. None of the other 12 deletion comparisons passed at that step. [Scores and controls](learning-geometry/native-cycles/) · [Learned axes and spline limits](learning-geometry/angles/)


### Do the offsets need to learn?

Learning projections with fixed offsets stayed inside the ±0.1 millinat tolerance in 32/32 comparisons against full training. Learning projections beat learning offsets alone on all 16 familiar comparisons. No external superiority test passed. [Full scores and controls](learning-geometry/offsets/) · [The offset as a key preference](learning-geometry/key-preference/) · [Four-cycle test](learning-geometry/attention-cycles/)

### Which parameters needed to keep learning?

The learned variants beat dot in seven of eight familiar comparisons, but only two cleared matched affine. No external test passed. The uncentered models with fixed lines from initialization retained 94.1–95.2% of their measured familiar gain over dot in an exploratory analysis. [Full perplexity and calibration tables](learning-geometry/plasticity/) · [Coordinate equivalence](learning-geometry/bend-coordinates/)

### How often do tokens encounter a moving boundary?

0.925–1.067% of features crossed, reaching 59.09–64.22% of positions per block. All 16 joint midpoint estimates favored it over the endpoint mixture, with zero passing individually. The exploratory equal-sample saving of 0.212 millionths of a nat per target was uncertain after affine matching. [Controls, scores and derivation](learning-geometry/boundary-crossing/)

### Which part of a bend mattered?

Rewinding all three factors together from update 512 to 128 cost 0.181–0.363 millinats per target on Reuters and 0.199–0.340 on BillSum. Strength contributed most. Boundary rewinds exceeded both matched controls in six of eight familiar comparisons. No external contrast cleared the rule. [Score tables and 192 tests](learning-geometry/curve-exchange/) · [Boundary geometry](learning-geometry/curve-sweep/)

### Which block contributed the growth?

At update 512 both blocks helped in all four variants on Reuters and BillSum. Growth since update 128 favored neither block reliably in direct comparisons. Neither block showed a reliable contribution on external panels. [Restoration orders, scores and intervals](learning-geometry/curve-parts/)


### What moved in the curved response from 128 to 512 updates?

A three-factor analysis on unit circles assigned 67.3–71.6% of the projected change to amplitude, 27.3–30.5% to output direction and 0.9–3.4% to bend direction and offset across eight block means. This is an exploratory function-space measurement. [Why a two-factor answer depends on normalization](learning-geometry/curve-factors/)


### When did the query curves start helping?

By update 128 all four variants showed a sustained benefit over fitted affine queries on Reuters and BillSum. Savings grew from 128 to 512 on both. External effects remained unresolved at every checkpoint. In one original model, final Reuters perplexity was 38.647 with curves vs 38.664 with the affine fit. [Four checkpoints and direct gap tests](learning-geometry/curve-time/)


### Can a partial step improve attention imitation?

Calibration on separate windows beat both endpoint fits for all 16 starts in all three layouts. The largest sample saved 0.938 trillionths of a nat of attention KL over ordinary regression. A fraction averaged across the other starts saved 0.939. No convincing next-token benefit. [Scope, formulas and decoder checks](learning-geometry/fit-blend/)


### Why did the attention fit overfit after one update?

With 240 prefixes, attention weighting added 37.80 trillionths of a nat of evaluation KL for 16 windows and 36.56 for 240 windows. With 3,600 prefixes the difference was −0.26 [−0.87, +0.29]. The pooled ordinary and attention fits retained 98.3% and 98.6% of the first head’s tiny mean next-token saving. [16 CPU starts, controls and exact decomposition](learning-geometry/fit-variation/)


### How concentrated was attention sensitivity before training?

At length 33 all 1,536 first-block head and prefix observations reached rank 32 with position embeddings. Average effective dimension under native attention was 9.44. Removing positions reduced mean rank to 22.21. [CPU initialization study and proof](learning-geometry/visible-directions/)

### Did a fitted affine replacement match the trained curves?

Keeping the learned curves saved 0.442–0.800 millinats per token against the primary affine fit on Reuters and BillSum. All eight familiar comparisons passed the three-control sign rule, none reached one millinat across controls and none of eight external comparisons passed. This is a frozen intervention. [Loss, perplexity, accuracy and adjusted intervals](learning-geometry/affine-query/)


### Which query changes moved attention after one readout update?

CPU diagnostic on the same second minibatches. Centering raised the effect of removing the quarter-turn sign-changing component from 0.035 to 0.174 billionths of a nat of attention KL in the random perpendicular model. Full removal fell from 2.237 to 0.379. [16 starts, head means and derivation](learning-geometry/key-metric/)

### What did the query learn beyond a constant?

After 512 updates, restoring input dependence above the training mean helped in 8/8 familiar comparisons and was unresolved in 8/8 external comparisons. [Two initializations and 64 contrasts](learning-geometry/mean-query/)

Separate CPU replication after one readout step on the next training batch. Centering moved the random perpendicular directional contribution from 0.093 to 0.783 millionths of a nat per token while total savings fell from 3.420 to 1.355. Initialization differed from HPG. [Intervention and proof](learning-geometry/quarter-step/)

### Does the familiar-source advantage survive matching?

Restoring nonlinear query corrections saved 4.89 millinats per token on pooled Reuters and BillSum. Matching tokens and context by the smaller count changed this to losses of 6.13 against Europe PMC and 6.59 against Kubernetes. Familiar weights on shared cells brought the benefit back in a descriptive check. [16 starts and matched intervals](learning-geometry/matched-sources/)

Updating on/off weights from observed tokens saved 0.28 to 1.29 millinats over constant equal weights. Only nonlinear BillSum cleared the one-millinat decision rule. Independent starts won all four nonlinear two-path comparisons. [Controls and dependence units](learning-geometry/branch-trust/)

### What changed when the query rotated?

On 16 random perpendicular starts at step 512, the first block devoted 90.7% of coefficient energy to addition. The twice-per-turn component accounted for 70.3% of angular variance after subtracting the mean response. These are geometry diagnostics on synthetic circles. [Measurements, derivation and checked threshold](learning-geometry/query-turn/)

### Did the better first step last?

Changing the query readout to follow the current gradient saved 0.069 millinats per token over updates 1–32 for random perpendicular queries. It cost 0.873 over updates 257–512. Neither the gradient nor momentum intervention met the prediction threshold against AdamW and dot. [16-start trajectories, held scores and checked derivation](learning-geometry/update-direction/)

### Did centering improve learned queries?

At 512 updates the random first block’s coefficient share for addition fell from 90.7% to 56.7%. No cell met the prediction threshold against original, reflection and dot. [16-start geometry, held scores and the limits of deletion tests](learning-geometry/query-centering/)

### What transfers across sources?

Restoring paired nonlinear query branches saved 4.19 and 5.58 millinats per token on Reuters and BillSum but cost 2.11 and 4.33 on Europe PMC and Kubernetes. The linear control also reversed. [Both blocks, restoration orders and intervals](learning-geometry/branch-transfer/)

Finer duration memory saved 4.13 millinats per token on Mathlib and cost 13.28 on BillSum. The separate neural training correction moved loss by less than one millinat on every panel. [Memory and information](learning-geometry/run-memory/) · [Conditional loss](learning-geometry/specialist-loss/)

### Does formatting specialization transfer to Mathlib?

On 57,600 targets in 384 modules, zero of eight primary tests passed. The secondary local mixture saved 51.26 [44.26, 57.12] millinats per target over fixed counts. On ordinary training, post hoc dot perplexity went from 3702.25 to 3477.51 and paired from 3699.66 to 3474.27. These are code token forecasts. [Full scorecard including accuracy, sham, intervals and two-model controls](learning-geometry/local-formatting/)

### Did the learned bends overshoot?

Restoring the bends increased loss by 0.72–2.46 millinats per token across two spline designs and two opened panels. All four initial savings slopes were negative. Reversing the final score change beat deletion in three of four adjusted comparisons. [16-start replay, intervals and proof](learning-geometry/spline-lift/)

### Does a more balanced first update help?

In the 16-start readout-only diagnostic, the first AdamW step saved 3.42 millionths of a nat per target on the next training batch, compared with 3.18 after rotating the random perpendicular features and 5.42 for a post hoc matched-length gradient step. [First-step geometry and proof](learning-geometry/optimizer-basis/)

### Which direction did the paired query learn first?

In two blocks and two initializations, 87–89% of the measured coefficient energy favored the sum on the first AdamW update. Centering the two features moved that share to 49–52% at identical initial predictions. These are first-step diagnostics. [Geometry, gradient decomposition and controls](learning-geometry/paired-directions/)

### What explains the advantage across all pairs?

Two specialists saved 3.22 / 5.82 / 7.81 / 17.87 millinats per token for dot and 3.03 / 6.07 / 7.71 / 17.83 for paired queries over the mixed pair on Europe PMC / Kubernetes / Reuters / BillSum. This descriptive extension reuses the same 16 starts. [Individual quality and the benefit of mixing](learning-geometry/pair-diversity/)

### Does mixing ordinary and specialist models help at the same model count?

With different training starts, the mixed dot pair cost 2.94 / 6.04 / 7.83 / 17.90 millinats per token against two specialist models on Europe PMC / Kubernetes / Reuters / BillSum. Adjusted intervals excluded zero on Reuters and BillSum. Each predictor reset its weights after 150 targets. [Matched pairs and the one-bit bound](learning-geometry/sequence-trust/)

### Does a dedicated repeat predictor help?

Ordinary training → targeted exclusion plus a count specialist. Direct perplexity over 16 starts.

| Panel | Targets | Dot | Paired query |
|---|---:|---:|---:|
| Europe PMC | 38,400 | 255.72 → 254.17 | 255.60 → 254.15 |
| Kubernetes | 15,000 | 411.60 → 406.29 | 411.80 → 406.21 |
| Reuters | 76,800 | 38.79 → 38.10 | 38.73 → 38.05 |
| BillSum | 76,800 | 17.17 → 16.14 | 17.14 → 16.12 |

Reuters and BillSum passed on previously used calibration panels. The four-panel rule failed. [Direct scores and decomposition](learning-geometry/space-specialist/)

### Does the query branch help on unseen passages from familiar sources?

Across 16 paired starts and 76,800 unseen targets per start, dot / orthogonal / sum-and-difference / linear control scored 3.60049 / 3.59897 / 3.59896 / 3.60005 nats per token. Removing the orthogonal branch cost 3.667 millinats on unseen text. Its advantage over separately trained dot was 1.523, below the 5 millinat criterion. [Accuracy, learning curves and matched assignments](learning-geometry/passage-exposure/)

### Can expert selection survive retraining?

Fixed-knot spline versus radial, millinats saved per token against the better fixed model. These choices use passage labels. Each window contains 150 targets.

| Panel | Windows | Oracle per fit | One oracle across fits | Choice from 15 other fits |
|---|---:|---:|---:|---:|
| Europe PMC | 256 | 11.07 | 2.60 | 0.56 |
| Kubernetes | 100 | 12.18 | 2.95 | −0.21 |

No common oracle reached 5 among the six frozen pairs. [All pairs, interpretation and proof](learning-geometry/expert-choice/)

### What does the model learn from repeated spaces?

Perplexity over 16 starts, end-to-end training. Each pair shows dot / paired orthogonal queries. Lower is better.

| Evaluation | Targets | Full objective | Repeats excluded | Random exclusion |
|---|---:|---:|---:|---:|
| Europe PMC | 38,400 | 255.72 / 255.60 | 253.89 / 253.87 | 257.53 / 257.47 |
| Kubernetes | 15,000 | 411.60 / 411.80 | 405.92 / 405.84 | 413.45 / 413.57 |

The two-panel criterion failed. Neither evaluation set tests repeated spaces. Full training-stream dot loss rose from 3.404 to 4.341 nats. A count specialist gives an estimated upper bound of 3.367 on that same training stream. [Mask controls](learning-geometry/formatting-loss/) · [Proof and bound](learning-geometry/run-head/)

### Does the paired branch help fit the training corpus?

Replay only, 3,584 already trained windows, 537,600 scored targets. The separate 512-window scale fit also uses training data. Lower training perplexity means closer fit on those examples.

| Arm | Native | Deleted | Scaled native | Scaled deleted |
|---|---:|---:|---:|---:|
| Dot | 30.018 | — | 30.014 | — |
| Orthogonal | 29.966 | 30.120 | 29.962 | 30.056 |
| Sum and difference | 29.966 | 30.119 | 29.962 | 30.056 |

Removal hurt on each training source and helped on both previously examined evaluation panels. [Training and evaluation contrasted](learning-geometry/training-reversal/) · [Binary formatting diagnostic](learning-geometry/space-forecast/)

### Can the early block train on its own?

Perplexity, 16 paired starts per cell, 512 updates, 38,400 abstract and 15,000 Kubernetes targets. Copied and independent refer to the auxiliary vocabulary weights at initialization. Both blocks use separate clipping groups throughout this study.

| Training | Dot abstracts | Paired abstracts | Dot Kubernetes | Paired Kubernetes |
|---|---:|---:|---:|---:|
| Final loss only | 255.72 | 255.60 | 411.60 | 411.80 |
| Joint, copied | 259.01 | 258.79 | 416.14 | 415.95 |
| Local, copied | 264.61 | 264.33 | 422.35 | 422.16 |
| Staged, copied | 261.34 | 261.15 | 417.63 | 417.48 |
| Joint, independent | 260.27 | 260.17 | 418.76 | 418.70 |
| Local, independent | 271.03 | 270.93 | 436.33 | 436.26 |
| Staged, independent | 266.24 | 266.15 | 429.06 | 429.00 |

Staged training reconnected the final gradient after update 256. It beat staying local. No staged or local arm cleared the joint and final-only controls. [Accuracy, uncertainty, data audit and training curves](learning-geometry/local-training/)

### Did paired nonlinear queries help prediction?

Six new arms, 16 paired starts each, 512 updates. Perplexity on previously opened data. Deletion keeps the trained backbone. The comparison of deletion against dot is descriptive.

| Panel | Targets | Dot | Orthogonal | After deletion | Sum and difference | After deletion |
|---|---:|---:|---:|---:|---:|---:|
| Abstracts | 38,400 | 255.30 | 255.20 | 254.66 | 255.19 | 254.64 |
| Kubernetes | 15,000 | 410.73 | 410.89 | 409.12 | 410.88 | 409.11 |

Neither main paired arm beat dot under the registered rule. Separately, changing score spread alone saved 0.629–1.491 millinats per target across the earlier spline families and panels. [Score decomposition, all 56 comparisons and geometric certificates](learning-geometry/paired-queries/)

### Do learned query splines help ordinary pretraining?

Six architectures × 16 paired starts. Each small decoder trained for 512 updates on 2,457,600 target exposures. Both panels were previously examined. Lower perplexity is better.

| Panel | Targets | Dot | Radial | Affine | Smooth SiLU | Fixed knots | Movable knots |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abstracts | 38,400 | 255.30 | 254.75 | 255.32 | 255.30 | 255.28 | 255.28 |
| Kubernetes | 15,000 | 410.73 | 411.81 | 410.91 | 410.95 | 410.95 | 410.88 |

Neither spline advanced. Removing the hinge terms reduced held loss in every start on both panels. [Accuracy, learning curves, causal edits and all 24 comparisons](learning-geometry/query-splines/).

### Can learned curves recover sign binding?

Synthetic diagnostic. Median fraction of 8,281 magnitude pairs with all four signs correct over ten starts. Separate bends 0%, one projected bend 78.4%, two soft experts 71.1%, explicit product 100%. Two trainable bends met the 95% threshold in 1/10 random starts and 9/10 starts with a random orthogonal frame and controlled scale. The grid and initialization follow-ups are exploratory. [Plots, proofs and controls](learning-geometry/spline-binding/).

### Can we preserve all top choices?

The protected probability mixture left every first choice unchanged. Perplexity fell from 145.98 to 141.01 on 19,200 abstract targets and 226.93 to 214.86 on 15,000 Kubernetes targets. It failed the Brier tolerance on both previously opened panels. [Controls, intervals and margin proof](learning-geometry/protected-confidence/).

### Does perpendicular initialization generalize across draws?

On the same synthetic binding grid, 12 new training samples crossed with 32 starts improved from 89.72% to 98.69% mean complete-set accuracy with perpendicular projections under Adam. The paired gain was 8.98 [4.16, 13.89] percentage points. A rotation-compatible update retained a 7.13-point gain. [All six contrasts and limitations](learning-geometry/frame-rotation/).

### What accounts for the teacher gap?

Conditional loss saved against the calibrated baseline in millinats per total target. Higher is better. Both panels were previously examined. Each has 16 paired starts across four settings.

| Panel | Targets | Direct labels | 50% teacher | Teacher only | Rotated teacher |
|---|---:|---:|---:|---:|---:|
| Abstracts | 19,200 | 34.741 | 33.314 | 3.211 | 1.373 |
| Kubernetes | 15,000 | 57.178 | 44.677 | 4.302 | 1.563 |

Direct labels beat the teacher in every start with the same one-step fit. [All 20 contrasts, including coverage and objective controls](learning-geometry/teacher-targets/README.md).

### Does learned confidence transfer to rOpenSci?

89 new article prefixes, 13,350 targets, 74 author or text groups, 16 paired starts and four equally weighted settings. Group probabilities held fixed.

| Method | NLL ↓ | Perplexity ↓ | Top-1 ↑ | Brier ↓ |
|---|---:|---:|---:|---:|
| Raw | 5.60951 | 273.011 | 11.182% | 0.96934 |
| Calibrated | 5.44209 | 230.924 | 11.285% | 0.95583 |
| Reader | 5.43898 | 230.206 | 11.287% | 0.95579 |
| Direct labels | 5.42028 | 225.942 | 11.063% | 0.95819 |
| Feedback | 5.43721 | 229.799 | 11.326% | 0.95543 |

The reader passed all three context-specific transfer tests. Direct fitting saved 18.696 [8.066, 30.371] millinats per token over the reader but lost ground on accuracy and Brier. [Frozen tests, exploratory checks and sensitivity](learning-geometry/ropensci-confidence/README.md).

### Does context-specific confidence help after global calibration?

On 100 previously opened Kubernetes articles, the reader saved 4.409 [3.873, 4.980] millinats per target against the calibrated baseline with group probabilities fixed. The two-decoder projection saved 6.223 and feedback saved 9.175. The reader also beat constant and shifted adjustments. 15,000 targets, 82 components, 16 paired starts, four equally weighted settings. [All eight comparisons and caveats](learning-geometry/calibrated-history/README.md).

### Do prefix features add information beyond the average adjustment?

Matching the raw reader's mean during training, centered slopes saved 24.27 [19.84, 29.08] millinats against the offset alone on 128 abstracts and 8.28 [6.17, 10.58] on 256 books. The gain over raw features on books was unresolved. Previously opened windows of 150 targets, 16 starts, 512 updates, no feedback into the decoder. [Learning curves and matched controls](learning-geometry/history-readers/README.md).

### Does training with prefix history transfer?

On 15,000 targets from 100 new Kubernetes articles, history feedback reduced calibrated NLL from 5.29866 to 5.28869 and perplexity from 200.07 to 198.08. The paired saving was 9.97 [7.96, 11.98] millinats per token across 16 starts and 82 author or text components. Both dot and radial benefited. [Test, scores and interpretation](learning-geometry/history-transfer/README.md).

### Can calibration protect a useful update under source shift?

A curvature bound saved 1.758 [0.276, 3.377] millinats per target on 128 abstracts and 0.250 [−0.847, 1.427] on 256 books against the original frequency helper. Both candidate rules failed the full comparison. Previously opened windows, 150 targets each, 16 training orders. [Metrics, controls and sensitivity](learning-geometry/step-bound/README.md).

### Does a useful gradient guarantee a better update?

With a fixed token-frequency predictor, centering the helper and scaling its intercept cost 0.39 millinats per target on abstracts and 6.88 on books at 512 steps. The same correction saved 106.06 and 64.41 with uniform scores. These are fixed-predictor diagnostics on previously opened 128 and 256 windows of 150 targets. [Controlled comparison and exact loss decomposition](learning-geometry/binary-step/README.md).

### When did the history signal start helping?

In a standalone binary test of next-token novelty, the joint helper went from costing 6.15 to saving 14.32 millinats per target on 128 abstract windows between updates 128 and 512. The same endpoints on 256 book windows went from costing 3.62 to saving 2.27. Fitting a multiplier on separate abstracts increased final savings to 31.79 on abstracts but cost 9.49 on books. All comparisons use position alone as the baseline. Detached training also changed sign. Both datasets were previously opened. [Learning curves, control results and exchange proof](learning-geometry/novelty-turn/README.md).

### Does a common confidence scale preserve the history advantage?

Across 256 previously examined book windows (38,400 targets, 16 paired starts), history training improved raw perplexity from **726.57 to 717.81**. With equal group probabilities it saved 21.95 millinats per target at unit scale and 8.78 [7.03, 10.55] at a common scale fitted on abstracts. Fitting the scales separately shifted that gap by 10.16 [9.56, 10.76] against history. With both group odds and temperature fitted separately, perplexity was 498.99 versus 499.59, an unresolved comparison. These settings pool dot and radial decoders. [Derivation, controls and uncertainty](learning-geometry/shared-scale/README.md) · [Move the scale](https://www.raulv.dev/KAM/results.html#shared-scale)

### Does the effect survive a change in batch order?

On 64 previously unscored Europe PMC abstracts (9,600 targets, 23 recurring journals), the first-moment transplant beat the weight copy within the correct group after four steps in **6/6 settings**. By step eight the comparison had reversed in **4/6**. Both boundary orders showed reversals whether or not the training stream changed. The two mid-epoch comparisons at step eight were unresolved. All settings use the same documents and starts. Neither an overall perplexity advantage nor a difference between attention rules follows.

On the earlier training trajectories, the gradient response opposed inherited motion at an angle exceeding 120° in all 192 measured cases from lag four through lag eight. [Controls, geometric analysis and 29 formal statements](learning-geometry/gradient-feedback/README.md) · [Interactive explanation](https://www.raulv.dev/KAM/results.html#gradient-feedback)

**Deleting a stored gradient hurt ordinary prediction.** On the same 64 abstracts, deleting the direct contribution after four updates increased raw loss by 0.828 and 0.528 millinats per target at steps eight and sixteen versus unchanged training. All eight adjusted intervals favored the controls across raw and calibrated scores, including a matched adaptive step length. [Exploratory results](learning-geometry/gradient-feedback/finite/tests.csv)

### Does optimizer history matter after matching the weights?

Both decoder copies made identical predictions one step after the intervention. Three further steps later the full first-moment transplant saved **2.974 millinats per target** [2.014, 3.991] within the correct group over copying weights alone. The second feed-forward block by itself helped within-group prediction but gave up that gain on the new-versus-seen decision. These are local interventions on 32 opened development abstracts (4,800 targets), 16 paired starts and two attention rules under two target policies.

Both copies preferred the same helper shift on average at lag 64. In books, lower-frequency competitors accounted for the net reciprocal rank loss. The fitted frequency correction passed 4 of 16 calibrated tests across books and development abstracts, below the requirement for fresh evaluation.

[Study and controls](learning-geometry/delayed-update/README.md) · [Interactive comparison](https://www.raulv.dev/KAM/results.html#delayed-update) · [Formal derivation](learning-geometry/delayed-update/math/README.md)

### What survives one corrected training update?

On 32 opened development abstracts, after four more training steps AdamW’s gradient average contributed **+2.119 millinats per target** within the correct group. Weights contributed −1.479 and the squared-gradient average −0.125. This eight-state follow-up used the same 16 starts, two queries and two target policies. At 64 further steps the own-helper advantage was +0.228 [0.076, 0.401], with the raw decoder unresolved at +0.089 [−0.057, 0.247]. A proposed gradient projection lost to both length-matched controls.

On 38,400 book targets (30,319 new pieces), history training saved 11.139 millinats per original target on new pieces at a shared raw scale versus detached training. It lowered reciprocal rank by 0.000517 per original target. The log-loss result reversed under the previous per-model calibration. The rank cost survives any common positive scale. No claim of attention superiority.

[Interventions, scores and controls](learning-geometry/optimizer-memory/README.md) · [Interactive state swaps](https://www.raulv.dev/KAM/results.html#optimizer-memory) · [Projection proof](learning-geometry/optimizer-memory/math/README.md)

### Which part of the decoder learned from the novelty shift?

On 32 opened development abstracts (4,800 targets), branching one AdamW update at step 512 saved **0.660 millinats per target within the correct group** [0.456, 0.869]. Restoring the second feed-forward block alone recovered 48% of that gain. Overall loss improved by **0.479** [0.236, 0.716] with the helper present. The raw effect was **0.155** [−0.112, 0.418]. Positive means lower loss. Each family uses four simultaneous paired 95% intervals over starts and documents. These are local effects averaged over both attention rules and both target policies.

With matched group odds on three opened sources (38,400 targets each), the history helper beat constant features on the new-piece contribution in all four settings per source. On books it still lost 5.768 millinats on new pieces per original target against detached training. The history helper did not clear the comparison with position alone. No radial superiority or new publisher claim follows.

[Block interventions and source results](learning-geometry/one-step/README.md) · [Interactive comparisons](https://www.raulv.dev/KAM/results.html#one-step) · [Formal counterexamples](learning-geometry/one-step/math/README.md)

### Can one independently trained weight reproduce nine?

On 128 opened development abstracts (19,200 targets, 16 paired starts), both the projected scalar and a simpler fixed multiplier matched the nine-weight constant helper within ±1 millinat per target. Both saved 3.66–6.36 millinats over the calibrated baseline. Neither passed the raw improvement rule. Using the correct list of seen tokens beat both a shuffled list and a frequency-based substitute in all four calibrated settings. These gains apply to the training recipe across dot and radial attention.

The fresh [Rust Project blogs](https://github.com/rust-lang/blog.rust-lang.org/tree/b852e3312d34ac1f417722b35783e4133fb57f2e) test used 128 articles (19,200 targets, 89 primary clusters). B is the original decoder, P uses position, C uses nine constant features, D is their scalar reduction and R uses example-specific history. All helpers were removed. H uses hard labels and S uses transition smoothing. Each model was recalibrated on the same separate abstracts. I is a constant odds adjustment and DR uses decoder odds and history.

| Query | Labels | Readout | B PPL | P PPL | C PPL | D PPL | R PPL | D top-1 | D MRR | D Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dot | H | DR | 213.429 | 212.422 | 212.145 | 212.145 | 211.981 | 11.55% | 0.1934 | 0.9525 |
| radial | H | DR | 212.760 | 211.824 | 211.446 | 211.446 | 211.249 | 11.68% | 0.1944 | 0.9522 |
| dot | S | DR | 211.053 | 209.812 | 209.540 | 209.540 | 209.333 | 11.60% | 0.1940 | 0.9523 |
| radial | S | DR | 210.043 | 208.744 | 208.307 | 208.308 | 208.101 | 11.72% | 0.1951 | 0.9519 |
| dot | H | I | 219.909 | 218.793 | 218.435 | 218.435 | 218.301 | 11.19% | 0.1897 | 0.9558 |
| radial | H | I | 219.184 | 218.142 | 217.696 | 217.696 | 217.524 | 11.29% | 0.1906 | 0.9554 |
| dot | S | I | 217.343 | 215.989 | 215.636 | 215.636 | 215.454 | 11.21% | 0.1903 | 0.9555 |
| radial | S | I | 216.264 | 214.855 | 214.346 | 214.346 | 214.168 | 11.34% | 0.1914 | 0.9551 |

The projected scalar cut perplexity by 0.60–0.89% versus B. It matched C under both readouts, but failed the consistent win rule against P. R beat D by 0.62–0.99 millinats in all eight primary settings. Seven remained resolved under expanded byline grouping. The results concern a single publisher and do not establish superiority of either attention type.

[Experiments and controls](learning-geometry/scalar-feedback/README.md) · [Publisher scores](learning-geometry/scalar-feedback/rust/scores.csv) · [Formal reduction](learning-geometry/scalar-feedback/proof.md) · [Interactive lesson](https://www.raulv.dev/KAM/results.html#scalar-feedback)

### Does the helper need each example’s actual history?

On **previously examined development data**, 128 abstracts supplied 19,200 next-token predictions per model, with 16 paired starts. We removed all helpers after training. The table compares mean log loss in millinats per target. Positive savings favor training with the correct history. Ranges span dot and radial queries with hard and smoothed targets.

| Alternative training signal | Raw savings at 512 | After calibration | Calibrated wins meeting the rule |
|---|---:|---:|---:|
| History from another example | 1.23–1.31 | 0.09–0.14 | 0/4 |
| Training-set mean at each position | 1.39–1.52 | 0.04–0.18 | 0/4 |

The mean control itself saved 3.69–6.36 over baseline after calibration in all four settings. At 1,024 updates on repeated data, history training beat position training on calibrated loss in only one setting. Neither result establishes equivalence. The separate Reuters comparison below did not include these two controls.

A nine-weight constant shift saved 3.66–6.36 millinats against the calibrated baseline. All four intervals for its difference from the position-dependent mean fit within the registered ±1 millinat margin. A one-weight intercept saved 2.52–4.01 against baseline but failed that equivalence test. Both still use the mask of new token IDs. On opened books, aligned training beat fixed means but still trailed baseline on three of four point estimates.

[Experiments, geometry and interval tables](learning-geometry/history-learning/README.md) · [First-step derivation and initial Lean proofs](learning-geometry/history-learning/first-step.md) · [Interactive lesson](https://www.raulv.dev/KAM/results.html#history-learning)

### Does training on repetition help on additional news stories?

On 114 additional Reuters stories (17,100 targets), we removed the nine-parameter training head and fitted the same scalar odds adjustment separately for each model on 128 calibration abstracts. Each row averages losses over 16 paired starts before exponentiating. H uses hard labels and S uses transition smoothing.

| Attention | Labels | Original PPL | Position PPL | History PPL | History top-1 |
|---|---|---:|---:|---:|---:|
| Dot | H | 29.577 | 29.379 | 29.101 | 31.17% |
| Radial | H | 29.307 | 29.114 | 28.836 | 31.43% |
| Dot | S | 30.070 | 29.827 | 29.542 | 31.16% |
| Radial | S | 29.790 | 29.541 | 29.259 | 31.44% |

History training beat the original and position controls with both prespecified readouts. The scalar adjustment beat the richer readout on every backbone here. The evidence covers additional stories from one service. Both attention rules benefited.

[Replication and limitations](learning-geometry/history-geometry/wire.md) · [All 44 comparisons](learning-geometry/history-geometry/wire-tests.csv) · [Full metrics](learning-geometry/history-geometry/wire-scores.csv)

### Can a model learn to predict repetition during pretraining?

On 128 **previously examined** development abstracts (19,200 targets, 16 paired starts, 512 updates), a nine-parameter history head improved the original outputs but lost to post-training calibration. Removing the head and applying the same calibration procedure separately to each backbone left a smaller gain in all four comparisons.

| Training | Attention | Baseline refit PPL | Joint refit PPL | Millinats saved per token |
|---|---|---:|---:|---:|
| Hard | Dot | 132.41 | 131.92 | 3.73 [1.05, 6.28] |
| Hard | Radial | 132.27 | 131.60 | 5.02 [2.33, 7.72] |
| Transition | Dot | 130.89 | 130.09 | 6.17 [3.47, 8.80] |
| Transition | Radial | 130.52 | 129.69 | 6.41 [3.71, 9.08] |

Paired start and paper intervals adjust for 36 tests. The matched position head also showed a small descriptive gain after refitting. A separate constrained state edit improved on two hidden-state controls but still lost to a direct odds offset. No attention-specific claim.

#### Independent readout transfer

On 292 new abstracts in 56 journal clusters (43,800 next-token targets), adding prefix history to calibrated decoder odds reduced perplexity about 3.3% versus a fitted offset. These are frozen original decoders. H uses hard labels and S uses transition smoothing. History denotes the compact predictor.

| Attention | Labels | Offset PPL | History PPL | History NLL | Top-1 | MRR | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| dot | H | 151.41 | 146.40 | 4.98633 | 13.75% | 0.2237 | 0.9416 |
| dot | S | 149.19 | 144.34 | 4.97218 | 13.81% | 0.2245 | 0.9418 |
| radial | H | 151.49 | 146.45 | 4.98666 | 13.74% | 0.2237 | 0.9416 |
| radial | S | 148.97 | 144.12 | 4.97063 | 13.80% | 0.2246 | 0.9418 |

History beat the offset and an affine calibration across all four settings. The full predictor including training statistics still saved 1.59–1.93 millinats over history. No radial-specific gain was tested. On separate opened news windows, joint training beat both the original and position-trained backbones after refitting. The same rule failed on books and bills.

[Methods, plots and controls](learning-geometry/history-geometry/README.md) · [Journal intervals](learning-geometry/history-geometry/transfer-tests.csv) · [Interactive geometry](https://www.raulv.dev/KAM/results.html#history-geometry)

### Does correcting repeat probability transfer to new sources?

On **257 independent journal abstracts from 57 journals** (38,550 predictions, 16 paired starts), separately calibrating the chance of repetition and the probabilities within each group cut perplexity about 10% for both attention rules. We fit calibration only on the original 256 development papers. H uses observed labels and S uses transition smoothing. B uses one global multiplier and J combines an odds offset with two conditional multipliers. Scores below exclude inference counts.

| Attention | Training | Calibration | NLL | PPL | Top-1 | MRR | Brier |
|---|---|---|---:|---:|---:|---:|---:|
| dot | H | B | 5.02788 | 152.609 | 13.58% | 0.2189 | 0.9410 |
| dot | H | J | 4.91751 | 136.662 | 13.99% | 0.2261 | 0.9390 |
| dot | S | B | 5.01015 | 149.926 | 13.63% | 0.2197 | 0.9410 |
| dot | S | J | 4.90578 | 135.068 | 14.05% | 0.2269 | 0.9390 |
| radial | H | B | 5.03019 | 152.961 | 13.50% | 0.2184 | 0.9411 |
| radial | H | J | 4.91801 | 136.730 | 13.95% | 0.2258 | 0.9389 |
| radial | S | B | 5.01013 | 149.925 | 13.61% | 0.2197 | 0.9409 |
| radial | S | J | 4.90446 | 134.891 | 14.04% | 0.2269 | 0.9388 |

With J fixed, S saved 11.74 [8.09, 15.67] millinats per token over H for dot and 13.54 [9.43, 17.81] for radial. The radial-minus-dot difference of 1.81 [−0.09, 3.71] remains unresolved. With the same inference count mixture the S gains were 0.07 [−2.78, 3.18] and 1.31 [−1.93, 4.69]. Intervals use paired starts and journal clusters with adjustment for 42 comparisons. The separate NLP panel retained only 51 of 80 required works and was never scored.

[Report and methods](learning-geometry/group-odds/README.md) · [All scores](learning-geometry/group-odds/journal-scores.csv) · [Contrasts](learning-geometry/group-odds/journal-tests.csv) · [Interactive explanation](https://www.raulv.dev/KAM/results.html#group-odds)

### Does transition training still help after calibrating confidence?

On **260 additional Europe PMC papers from 64 journals**, fitting confidence reduced the transition training gain by about 60%. A smaller improvement remained on both attention rules. We fitted one positive logit multiplier per model and start using the original 256 development papers and scored 39,000 new targets per start. The fixed 0.88 control was chosen from earlier development work. Sixteen starts are paired. The loss comparisons resample starts and whole journals with intervals adjusted across 44 tests. The practical cutoff is ten millinats per target in the point estimate with a positive statistical decision.

NLL, perplexity and Brier are lower when predictions improve. Top-1 and mean reciprocal rank are higher when rankings improve. The final column adds the same 1/8 conditional count mixture after scaling. The other columns use the neural predictions alone.

| Attention | Training | Multiplier | NLL | PPL | Top-1 | MRR | Brier | PPL with counts |
|---|---|---|---:|---:|---:|---:|---:|---:|
| dot | Hard | 1 | 5.26355 | 193.17 | 13.22% | 0.21268 | 0.95714 | 178.69 |
| dot | Hard | Fitted | 5.12788 | 168.66 | 13.22% | 0.21268 | 0.94441 | 161.36 |
| dot | Hard | 0.88 | 5.15672 | 173.59 | 13.22% | 0.21268 | 0.94651 | 164.72 |
| dot | Transition | 1 | 5.20976 | 183.05 | 13.28% | 0.21367 | 0.95320 | 173.31 |
| dot | Transition | Fitted | 5.10684 | 165.15 | 13.28% | 0.21367 | 0.94444 | 159.96 |
| dot | Unigram | 1 | 5.20195 | 181.63 | 13.33% | 0.21352 | 0.94972 | 172.33 |
| dot | Unigram | Fitted | 5.15601 | 173.47 | 13.33% | 0.21352 | 0.94491 | 166.43 |
| dot | Uniform | 1 | 5.20832 | 182.79 | 13.28% | 0.21298 | 0.95055 | 171.06 |
| dot | Uniform | Fitted | 5.18489 | 178.55 | 13.28% | 0.21298 | 0.94563 | 168.41 |
| radial | Hard | 1 | 5.26639 | 193.71 | 13.23% | 0.21266 | 0.95735 | 178.80 |
| radial | Hard | Fitted | 5.13065 | 169.13 | 13.23% | 0.21266 | 0.94454 | 161.56 |
| radial | Hard | 0.88 | 5.15959 | 174.09 | 13.23% | 0.21266 | 0.94670 | 164.89 |
| radial | Transition | 1 | 5.21018 | 183.13 | 13.30% | 0.21376 | 0.95323 | 173.18 |
| radial | Transition | Fitted | 5.10764 | 165.28 | 13.30% | 0.21376 | 0.94443 | 159.95 |
| radial | Unigram | 1 | 5.20118 | 181.49 | 13.36% | 0.21386 | 0.94969 | 172.03 |
| radial | Unigram | Fitted | 5.15527 | 173.34 | 13.36% | 0.21386 | 0.94485 | 166.19 |
| radial | Uniform | 1 | 5.21232 | 183.52 | 13.25% | 0.21276 | 0.95066 | 171.44 |
| radial | Uniform | Fitted | 5.18886 | 179.26 | 13.25% | 0.21276 | 0.94573 | 168.81 |

**The result depends on which models get calibrated.** Multiplying only the hard-label model’s logits by 0.88 beat uncalibrated transition training by 53.04 millinats per target for dot and 50.59 for radial. With a separately fitted multiplier for each model, transition training beat hard labels by **21.04 [16.83, 25.25]** for dot and **23.01 [19.06, 27.04]** for radial. It also beat calibrated unigram by 49.17 and 47.62 and calibrated uniform by 78.05 and 81.21. Both rules cleared the practical threshold without counts.

Before fitting, the transition advantage over hard labels was 53.79 and 56.20. Calibration reduced it by 32.75 [28.84, 36.67] and 33.20 [29.29, 37.08]. With the inference count table, the fitted advantages fell to 8.704 [5.31, 12.20] and 10.020 [6.84, 13.29]. Only the radial point estimate just cleared the ten-millinat cutoff there. Both beat both simpler smoothing controls with counts.

None of four direct attention comparisons established a larger training response for radial. Without counts, the fitted radial minus dot gain was 1.97 [−0.27, 4.28] millinats. The earlier interaction on 194 different papers did not replicate in this sample. This result supports a benefit of the training procedure under both rules. It leaves superiority of either attention rule unresolved.

The mean fitted multipliers for dot and radial respectively were 0.796 and 0.796 for hard labels, 0.821 and 0.821 for transition, 0.881 and 0.881 for unigram and 0.921 and 0.921 for uniform. No fit reached a boundary. All unblended top choices, ties and target ranks were unchanged by scaling. The highest unblended top-1 accuracy was from unigram training. Transition training achieved the lowest fitted log loss.

[Full report and 31 Lean results](learning-geometry/temperature/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#temperature)

### Does conditional smoothing transfer across journals?

On 194 new Europe PMC papers from 38 journals, both unigram and transition-based soft training improved next-token log loss over hard labels. **The extra benefit of using the preceding token during training remained uncertain.** We used 16 paired starts per rule, 512 updates, 150 targets per paper and 29,100 predictions per start. The table at inference mixes in 1/8 transition probabilities among IDs absent from the prefix. NLL and perplexity are lower when predictions improve. Top-1 is accuracy.

| Attention | Training | NLL | PPL | Top-1 | NLL + table | PPL + table | Top-1 + table |
|---|---|---:|---:|---:|---:|---:|---:|
| dot | Hard | 5.12524 | 168.21 | 13.95% | 5.05321 | 156.52 | 14.08% |
| dot | Transition | 5.08020 | 160.81 | 14.00% | 5.03019 | 152.96 | 14.08% |
| dot | Unigram | 5.08675 | 161.86 | 14.03% | 5.03810 | 154.18 | 14.14% |
| dot | Uniform | 5.09935 | 163.92 | 13.98% | 5.03778 | 154.13 | 14.09% |
| radial | Hard | 5.12879 | 168.81 | 13.92% | 5.05453 | 156.73 | 14.05% |
| radial | Transition | 5.08067 | 160.88 | 13.99% | 5.02947 | 152.85 | 14.07% |
| radial | Unigram | 5.08570 | 161.69 | 14.02% | 5.03641 | 153.92 | 14.13% |
| radial | Uniform | 5.10314 | 164.54 | 13.94% | 5.03975 | 154.43 | 14.05% |

Without the table, transition training saved 45.03 [37.52, 52.48] millinats per target for dot and 48.12 [40.50, 55.74] for radial over hard training. It beat uniform smoothing, yet its advantage over unigram was 6.55 [−5.14, 18.24] and 5.03 [−6.41, 17.13]. With the table, savings over hard training shrank to 23.01 and 25.07 and neither comparison with simple smoothing resolved. Both unigram and transition training exceeded the ten-millinat practical threshold versus hard labels with and without counts.

Radial improved more from its own hard-label baseline. Its additional response was 3.09 [0.71, 5.73] millinats for transition training and 4.60 [1.17, 7.79] for unigram. Radial started 3.56 millinats behind dot. The interaction measures the change from baseline. It does not establish superior final predictions. Intervals use paired starts and whole journals adjusted over 22 comparisons.

**Separate development checks.** On the original 256 papers, transition training improved the conditional choice among new tokens relative to unigram training. Loss on familiar tokens offset that gain. A scalar confidence adjustment on the ordinary model beat the combination of a hard-trained body with a unigram-trained normalization and classifier. Neither state swaps nor temperature corrections were part of the new-journal test.

[Interactive checkpoints](https://www.raulv.dev/KAM/results.html#soft-learning) · [Methods, scores and Lean proof](learning-geometry/soft-learning/README.md)

### Can count interpolation and the geometric readout transfer together?

**Yes on next-token log loss.** On 255 fresh Europe PMC abstracts from 38 additional journals, both attention rules benefited from the same two changes. A count table supplied most of the improvement. The geometric readout added almost the same amount to dot and radial. The difference in incremental gains was −0.010 [−0.445, 0.476] millinats per target for radial minus dot. This comparison does not establish equivalence.

Each paper contributed 150 predictions, giving 38,250 targets per start. Scores average over 16 paired starts per rule. Lower NLL, perplexity and Brier are better. Higher top-1 and mean reciprocal rank are better. The counts apply only within the probability mass of tokens absent from the prefix. Dynamic uses the learned geometric readout. Both combines it with the 1/8 count mixture. Point mix and last mix use restricted readouts with counts, trained on the current token plus position or on the token alone. Unigram and uniform replace the count component with simpler distributions.

| Attention | Readout | NLL | Perplexity | Top-1 | MRR | Brier |
|---|---|---:|---:|---:|---:|---:|
| dot | base | 5.29187 | 198.72 | 12.64% | 0.20752 | 0.96175 |
| dot | dynamic | 5.28289 | 196.94 | 12.67% | 0.20779 | 0.96023 |
| dot | count | 5.21517 | 184.04 | 12.76% | 0.20964 | 0.95744 |
| dot | both | 5.20858 | 182.83 | 12.79% | 0.20997 | 0.95628 |
| dot | point mix | 5.21112 | 183.30 | 12.78% | 0.20993 | 0.95658 |
| dot | last mix | 5.21675 | 184.33 | 12.79% | 0.20995 | 0.95733 |
| dot | unigram | 5.25236 | 191.02 | 12.73% | 0.20815 | 0.95503 |
| dot | uniform | 5.25591 | 191.69 | 12.73% | 0.20884 | 0.95485 |
| radial | base | 5.29545 | 199.43 | 12.59% | 0.20709 | 0.96223 |
| radial | dynamic | 5.28638 | 197.63 | 12.60% | 0.20727 | 0.96064 |
| radial | count | 5.21631 | 184.25 | 12.71% | 0.20927 | 0.95781 |
| radial | both | 5.20972 | 183.04 | 12.75% | 0.20964 | 0.95660 |
| radial | point mix | 5.21260 | 183.57 | 12.72% | 0.20953 | 0.95697 |
| radial | last mix | 5.21801 | 184.57 | 12.74% | 0.20954 | 0.95770 |
| radial | unigram | 5.25414 | 191.36 | 12.67% | 0.20771 | 0.95545 |
| radial | uniform | 5.25899 | 192.29 | 12.67% | 0.20836 | 0.95527 |

The count mixture saved **76.70 [68.19, 84.60]** millinats for dot and **79.15 [70.54, 87.15]** for radial against base. Adding the geometric readout saved a further **6.60 [5.10, 8.09]** and **6.59 [5.15, 8.03]** over counts. Both cleared the prespecified thresholds of 30 and 3, respectively. The combination beat the token-plus-position mixture by 2.55 [1.23, 3.82] and 2.88 [1.38, 4.26]. All fourteen within-rule tests passed across all sixteen starts. Intervals use paired journal and start resampling adjusted across fifteen contrasts.

Top-1 improved by only about 0.15 percentage points from base to both. Uniform mixing had the lowest Brier score for both rules. These metrics capture different changes in the predictive distribution. A log-loss gain can come from giving a rare correct token more probability even if it never becomes the top guess.

**Separate development experiments.** On 256 previously examined abstracts, training the entire decoder with soft targets for 512 updates lowered perplexity without a table from 175.70 to 167.67 for dot and 175.73 to 167.25 for radial. Training by mixture likelihood raised perplexity above 225 for both. The fresh papers tested inference changes only.

[Methods, controls and proof audits](learning-geometry/count-transfer/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#count-transfer)

Soft targets from unigram frequencies reached 167.47 and 166.98 perplexity on development text. Neither model showed a reliable training advantage for predecessor-specific labels over unigram or uniform smoothing. At inference, predecessor-specific counts beat both alternatives on the new journals.

### How much history helps after adding a simple count baseline?

These are development results on 256 previously examined abstracts, 38,400 next-token predictions per start, 16 paired starts. The base and protection rule always see the full prefix. We restrict only the extra rank-16 readout. Positive values are **millinats saved per target** relative to the unmodified base. The last column gives the gain from adding the readout to the count mixture.

| Attention | Frozen, last ID and position | Retrained, last ID and position | Full readout | 1/8 bigram mixture | Both | Added over mixture |
|---|---:|---:|---:|---:|---:|---:|
| Dot | 4.33 | 5.12 | 8.64 | 72.44 | 78.69 | 6.25 [4.93, 7.57] |
| Radial | 4.36 | 4.68 | 8.52 | 73.95 | 80.05 | 6.10 [4.79, 7.40] |

The full readout beat its pointwise refit. A fixed probability mixture with training bigrams gave a larger improvement and required separate count storage. The combination beat both on abstracts. Adding the full readout to the mixture slightly hurt on news. The incremental estimates use paired starts and papers with ten comparisons in the combination study. We have no evidence here of a radial advantage or of count-mixture transfer on new journals.

[History, controls and proofs](learning-geometry/history-path/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#history-path)

Holding the weight at 1/8, the correct bigram rows beat unigram interpolation by 47.14 [41.01, 53.27] and 47.30 [41.18, 53.40] millinats. Uniform and row-shuffled controls also lost. [Smoothing controls](learning-geometry/history-path/backoff-tests.csv)

### Does a complementary readout transfer to other journals?

The selection rule was frozen before scoring. Remove the part of the delayed readout’s score change that falls within the existing output layer’s centered column space. Preserve the probability of every token already in the prefix. Compare with the unmodified base, the full protected edit and a shuffled projection matched in edit length.

We tested 294 new papers from 38 journals outside the prior journal panels. Each paper contributes one window of 150 next-token targets, 44,100 total. Metrics average over 16 paired starts at pass four. NLL is in nats per target. Perplexity is exp(mean NLL). Higher top-1 and reciprocal rank are better, lower multiclass Brier is better.

| Attention | Readout | NLL | Perplexity | Top-1 | MRR | Brier |
|---|---|---:|---:|---:|---:|---:|
| dot | base | 5.20169 | 181.58 | 13.34% | 0.21600 | 0.95543 |
| dot | full | 5.22207 | 185.32 | 13.34% | 0.21608 | 0.95725 |
| dot | perpendicular | 5.19276 | 179.96 | 13.38% | 0.21635 | 0.95392 |
| dot | control | 5.21077 | 183.24 | 13.35% | 0.21608 | 0.95621 |
| radial | base | 5.20242 | 181.71 | 13.35% | 0.21605 | 0.95553 |
| radial | full | 5.22358 | 185.60 | 13.32% | 0.21591 | 0.95733 |
| radial | perpendicular | 5.19351 | 180.10 | 13.38% | 0.21637 | 0.95396 |
| radial | control | 5.21182 | 183.43 | 13.33% | 0.21598 | 0.95629 |

The perpendicular edit beat base, full and the matched control in every start for both rules. It saved 8.93 [7.46, 10.41] and 8.90 [7.45, 10.38] millinats per target versus the respective bases. Radial minus dot incremental gain was −0.023 [−0.449, 0.401]. The shared correction transferred. An attention-specific advantage remains unresolved. Top-1 accuracy changed by about 0.04 percentage points for each.

Intervals use paired training starts and intact journals with a seven-test adjustment. The convenience sample is concentrated in March 2025. Context exchanges and factor tests were confined to earlier development papers.

[Methods, scores and proofs](learning-geometry/context-credit/README.md) · [Interactive explanation](https://www.raulv.dev/KAM/results.html#context-credit)

### Can an extra readout improve prediction on new abstracts?

Keeping only the change perpendicular to the existing output layer reduced perplexity by about 0.92% for each attention rule. The full change hurt both. We froze this rule after inspecting 256 earlier abstracts. The confirmation set contains 119 other papers from six familiar journals, 150 next-token targets each, 17,850 total. All rows use 16 starts at pass four. NLL is in nats per target. Perplexity is exp(mean NLL). Top-1 and MRR measure rank, and lower multiclass Brier is better.

| Attention | Readout | NLL | Perplexity | Top-1 | MRR | Brier |
|---|---|---:|---:|---:|---:|---:|
| dot | base | 5.19380 | 180.15 | 13.64% | 0.21938 | 0.95144 |
| dot | full | 5.21179 | 183.42 | 13.68% | 0.21973 | 0.95311 |
| dot | perpendicular | 5.18451 | 178.49 | 13.72% | 0.22005 | 0.94953 |
| dot | control | 5.20195 | 181.63 | 13.67% | 0.21966 | 0.95215 |
| radial | base | 5.19646 | 180.63 | 13.72% | 0.21991 | 0.95138 |
| radial | full | 5.21542 | 184.09 | 13.72% | 0.22004 | 0.95307 |
| radial | perpendicular | 5.18718 | 178.96 | 13.79% | 0.22052 | 0.94947 |
| radial | control | 5.20501 | 182.18 | 13.74% | 0.22015 | 0.95208 |

The control permutes token rows within frequency bands and matches the remaining edit’s length. Both perpendicular edits beat base, full and control in every start. Loss savings versus base were 9.29 [7.11, 11.46] and 9.28 [7.06, 11.50] millinats per target for dot and radial. Radial gained −0.009 [−0.502, 0.519] more than dot, an unresolved difference. Intervals use paired start and paper resampling with a seven-comparison adjustment. Journal resampling preserved the decisions. Most papers share an author key with the prior frame.

[Worked example and proof](learning-geometry/output-geometry/README.md) · [Interactive geometry](https://www.raulv.dev/KAM/results.html#output-geometry)

### Does delayed fitting still help at pass four?

Perplexity on previously examined scientific abstracts, 16 starts and 38,400 targets per start. Lower is better. Each extra readout receives 512 updates. Delayed training requires replay.

| Model | Base | Online | Delay final pass | Delay every pass |
|---|---:|---:|---:|---:|
| Dot | 175.70 | 179.27 | 179.01 | 179.57 |
| Radial | 175.73 | 179.48 | 179.22 | 179.82 |

Delaying the final pass beat online fitting but raised loss against the base by 18.67 [15.84, 21.54] millinats per target for dot and 19.65 [16.75, 22.63] for radial. Neither delay schedule passed. [Training controls and full metrics](learning-geometry/timing-check/README.md) · [Visual comparison](https://www.raulv.dev/KAM/results.html#timing-check)

### Does confidence explain the reversal on abstracts?

Initial saving in millinats per target for a fixed second-pass edit. Each column identifies the source of the sorted probabilities and the ranking of token IDs. Higher is better. These are diagnostics on 256 previously examined abstracts with 150 targets per start per document.

| Model | Both first | Later values only | Later ranking only | Both later |
|---|---:|---:|---:|---:|
| Dot | +40.53 | +20.75 | +15.47 | −7.23 |
| Radial | +39.96 | +20.19 | +14.91 | −7.74 |

The base conditional loss contribution improved in both architectures. Either isolated replacement left a positive slope, while the joint replacement reversed it. [Proof and matched interventions](learning-geometry/rank-shift/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#rank-shift)

#### Timing of conditional training

Full-step saving against the second-pass base, millinats per target. Negative values mean worse predictions. Both versions saw identical second-pass batches and head update counts. Delayed fitting used the finished second checkpoint and required replay.

| Source | Dot online → delayed | Radial online → delayed |
|---|---:|---:|
| Reuters | +3.49 → +24.38 | +3.23 → +23.68 |
| BillSum | +3.90 → +23.68 | +4.04 → +23.56 |
| Books | −36.50 → −15.93 | −36.61 → −15.16 |
| Abstracts | −15.87 → +4.52 | −16.37 → +3.98 |

The adjusted intervals for delayed savings on abstracts were [0.89, 8.06] for dot and [0.06, 7.78] for radial. Other panels are descriptive. Every panel had been examined before this study. [Training comparison and controls](learning-geometry/rank-shift/README.md#can-the-readout-catch-up)

### Can a smaller correction recover the loss?

We replayed the conditional readout on 256 previously examined windows × 150 positions per source, with 16 starts per model. The slope is the instantaneous saving at zero strength. Both columns use millinats per target, with positive values favoring the correction.

| Source | Dot slope | Dot full saving | Radial slope | Radial full saving |
|---|---:|---:|---:|---:|
| Reuters | 9.97 | 2.91 | 9.52 | 2.51 |
| BillSum | 8.95 | 2.40 | 8.89 | 2.33 |
| Books | −30.22 | −41.17 | −30.82 | −41.89 |
| Abstracts | −10.66 | −20.13 | −11.58 | −21.06 |

Every positive common strength worsens average loss on each of the last two panels for both frozen models at the final pass. [Derivation, mechanism and checked theorem](learning-geometry/conditional-direction/README.md) · [Training curves](https://www.raulv.dev/KAM/results.html#direction)

#### Independent document check for the reweighted dot readout

| Source | Targets per start | Base → W perplexity | Base → W accuracy | Saving in millinats with adjusted interval |
|---|---:|---:|---:|---:|
| Reuters | 38,400 | 27.802 → 27.781 | 31.77% → 31.74% | +0.772 [−0.131, 1.655] |
| BillSum federal | 28,050 | 25.606 → 25.586 | 38.73% → 38.69% | +0.758 [−0.331, 1.805] |

The gain failed the two-source replication rule. Each interval includes zero. [Screening, paired inference and caveats](learning-geometry/conditional-direction/README.md#separate-dot-validation-on-screened-works) · [Aggregate scores](learning-geometry/conditional-direction/confirmation.csv)

### Can training protect familiar tokens?

Perplexity on previously inspected panels, 256 windows × 150 targets per source per fit, 16 starts. Each protected readout adds 35,808 parameters. O learns ordinary token loss, W upweights new targets and C learns their conditional distribution. Accuracy compares base to C. Lower perplexity is better.

| Source | Model | Base | O | W | C | Top-1 accuracy |
|---|---|---:|---:|---:|---:|---:|
| Reuters | Dot | 24.041 | 24.016 | 24.010 | 23.971 | 33.58 → 33.60% |
| Reuters | Radial | 23.823 | 23.803 | 23.798 | 23.764 | 33.77 → 33.77% |
| BillSum | Dot | 23.677 | 23.642 | 23.632 | 23.620 | 38.19 → 38.16% |
| BillSum | Radial | 23.448 | 23.418 | 23.409 | 23.393 | 38.43 → 38.40% |
| Books | Dot | 764.12 | 793.16 | 789.51 | 796.24 | 4.93 → 4.92% |
| Books | Radial | 753.86 | 782.96 | 779.56 | 786.11 | 5.01 → 5.00% |
| Abstracts | Dot | 175.70 | 178.46 | 178.18 | 179.27 | 13.82 → 13.80% |
| Abstracts | Radial | 175.73 | 178.60 | 178.35 | 179.48 | 13.87 → 13.85% |

C beat both matched controls on Reuters. Neither comparison cleared the adjusted threshold on BillSum. Books and abstracts worsened descriptively. Only dot W qualified for separate validation against its base. [Three linked studies and 32 Lean results](learning-geometry/conditional-training/README.md) · [Interactive explanation](https://www.raulv.dev/KAM/results.html#conditional-training)

### Does the older-text effect repeat on new documents?

Native perplexity and next-token accuracy use four fixed positions per window, averaged over 16 paired starts. Gains are millinats per target from keeping the original history over an unrelated prefix. The last column counts only better token discrimination within the group absent from both prefixes and the retained 16 inputs, averaged over all targets.

| Source | Model | Targets | PPL | Accuracy | Gain | Absent contribution |
|---|---|---:|---:|---:|---:|---:|
| Reuters | Dot | 1,024 | 36.39 | 30.29% | 129.56 | 52.42 |
| Reuters | Radial | 1,024 | 36.00 | 30.39% | 140.61 | 56.90 |
| BillSum | Dot | 384 | 19.24 | 38.02% | 122.84 | 14.43 |
| BillSum | Radial | 384 | 19.05 | 38.36% | 128.05 | 18.19 |

The key–value interaction replicated for both models on both sources. The absent contribution passed the adjusted tests only on Reuters. Between-model differences are descriptive. These scores use fewer positions than full-window benchmarks. [Details, interval estimates and the conditional probability proof](learning-geometry/fresh-restoration/README.md).

### What does attention recover from older text?

Each cell reports millinats saved per target relative to an unrelated prefix, higher is better. Keep the most recent 16 inputs and replace the older prefix. Restore the original keys or values at older positions in both layers. The last column instead supplies the original text shuffled in eight-token blocks.

| Source | Scorer | Keys | Values | Both | Original text | Shuffled |
|---|---|---:|---:|---:|---:|---:|
| Reuters | Dot | −69.45 | +20.83 | +153.22 | +153.99 | +117.68 |
| Reuters | Radial | −76.72 | +23.20 | +177.39 | +177.94 | +130.61 |
| BillSum | Dot | −165.94 | −66.75 | +110.46 | +110.70 | +106.94 |
| BillSum | Radial | −222.82 | −99.24 | +110.34 | +110.69 | +108.64 |

All four joint effects and interactions passed their adjusted tests. Correcting only keys hurt in all four. Neither model showed a consistent value-only benefit. These opened panels use four targets per window, 256 windows per source and 16 paired starts. They measure intervention effects on trained models. [Loss accounting, controls, uncertainty and Lean proofs](learning-geometry/paired-restoration/README.md).

### Does radial attention benefit from longer context?

Perplexity on 256 windows of 150 targets per source, pooled over 16 paired seeds. Each cell gives **dot / radial**, lower is better. Models trained separately for 512 steps with the same data, ABAB order, starts, learning rates, parameter count and dense tensor shapes. Width includes the current key. All panels were previously examined.

| Visible keys per layer | Reuters | BillSum | Books | Abstracts |
|---|---:|---:|---:|---:|
| 3 | 24.05 / 23.93 | 22.89 / 22.65 | 714.11 / 718.91 | 182.95 / 183.32 |
| 16 | 24.62 / 24.37 | 21.99 / 21.75 | 701.72 / 702.78 | 178.44 / 178.61 |
| 150 | 24.04 / 23.82 | 23.68 / 23.45 | 764.12 / 753.86 | 175.70 / 175.73 |

Radial reduced loss against dot on both primary sources at 16 and 150 keys. Neither width showed a confirmed increase in the radial advantage over three keys across both primary sources. Books and abstracts are descriptive. The books ranking flips at 150, where both models have worse perplexity than at 16. [Learning curves, controls and proofs](learning-geometry/local-history/README.md).

### What improves with a fixed training budget?

Across 16 paired starts, both dot and radial decoders predicted held Reuters and BillSum text better when the last pass introduced new documents. In a separate test with identical document counts, alternating cohorts also helped. Both used 2,457,600 target exposures per fit.

| Test | Reuters perplexity reduction | BillSum perplexity reduction |
|---|---:|---:|
| Broader coverage, dot | 1.40% | 1.37% |
| Broader coverage, radial | 1.46% | 1.40% |
| Alternating, dot | 0.20% | 0.21% |
| Alternating, radial | 0.23% | 0.20% |

Each source has 256 held works with 150 targets per work. The two contrasts use different baselines. Coverage gains also appeared on previously examined books and abstracts. Radial had lower loss on news and bills, while dot had lower loss on books. [Compare the schedules](../demo/results.html#training-coverage) · [Absolute scores, paired intervals, source checks and proofs](learning-geometry/training-coverage/)

### Can a single confidence change explain the exposure gap?

**About 96% of the gap remained** after correcting final scores by the best common multiplier fitted on a training probe. Sharpening attention helped the correct token’s mean log rank on familiar texts and hurt it on excluded texts. Multiplying all output scores by one positive number cannot change any rank. This rules out a uniform rescaling as a full explanation. The mechanism inside the decoder remains open.

| Source | Start | Original gap | Corrected gap [adjusted 95%] | Corrected saving on excluded text |
|---|---|---:|---:|---:|
| Reuters | Dot | 0.999 | 0.964 [0.922, 1.008] | −0.342 |
| Reuters | Radial | 1.082 | 1.047 [1.011, 1.082] | −0.353 |
| BillSum | Dot | 0.655 | 0.628 [0.594, 0.658] | −0.270 |
| BillSum | Radial | 0.738 | 0.712 [0.690, 0.737] | −0.300 |

Gaps are familiar minus excluded savings in millinats per token, with two cohorts of 512 texts per source and 150 targets per text. The eight primary intervals are adjusted over 16 paired seeds, conditional on previously examined documents. A separate fixed edit on 128 texts per cohort helped excluded texts after one pass and hurt by pass three on both sources and starts. Every seed showed growth in the gap between passes one and four. The effects are small. These tests establish no quality advantage for radial attention. [Try the rank demo](../demo/results.html#confidence-and-rank) · [Curves, absolute scores and proofs](learning-geometry/confidence-and-rank/)

### Does the benefit follow the training documents?

**Yes, for a small attention temperature adjustment.** We traded training cohorts between matched decoders and tested each version on both cohorts. On both sources and both starting rules, all 16 paired seeds favored the step on familiar texts and opposed it on excluded texts. Values below are reductions in next-token loss in millinats per token. Positive means better.

| Source | Start | Trained on | Excluded | Difference with adjusted 95% interval |
|---|---|---:|---:|---:|
| Reuters-21578 | Dot | +0.653 | −0.346 | +0.999 [0.957, 1.042] |
| Reuters-21578 | Radial | +0.724 | −0.358 | +1.082 [1.044, 1.120] |
| BillSum | Dot | +0.386 | −0.269 | +0.655 [0.620, 0.683] |
| BillSum | Radial | +0.439 | −0.299 | +0.738 [0.716, 0.764] |

Each source has two fixed panels of 512 documents with 150 targets each. Intervals cover the 12 primary comparisons over paired seeds, conditional on these previously examined panels. The changes are small. The distinct key-penalty step failed to improve average loss in any of the four excluded cells. [See the crossover](../demo/results.html#exposure-crossover) · [Methods, absolute NLL, perplexity, controls and Lean proofs](learning-geometry/exposure-crossover/)

### What does a repetition advantage establish?

Two loss tables can yield the same apparent benefit even when one learner ignores its second training block. Scoring the other panel separates a retained first-block advantage from a first-by-second interaction. This is a mathematical example. [Try the slider](../demo/results.html#repetition-identity) · [Read the derivation and Lean proofs](learning-geometry/repetition-identity/README.md)

### How much can temperature reproduce?

For the learned penalty heads, the best single temperature adjustment left **98.3%** of local squared penalty sensitivity from the dot start and **81.0%** from the radial start at step 512. This post hoc measurement on training prefixes describes two directions in score space. Prediction quality still failed to beat the fixed rules. [Derivation, figure and 18 checked Lean statements](learning-geometry/penalty-geometry/README.md)

### Does learning a key penalty improve pretraining on new works?

**The fixed controls held up.** Across 16 paired blocks and 128 fits, the per-head penalty beat learned temperature by 10.30–11.22 millinats per target. It did not beat the fixed rules. Each fit used 512 updates, four passes over 614,400 target positions. The table gives perplexity on 256 previously unscored works per panel, 150 targets each.

| Source and starting rule | Fixed | Learned head penalty | Learned temperature | Shared layer penalty |
|---|---:|---:|---:|---:|
| Books · dot | 745.68 | 747.12 | 755.37 | 747.44 |
| Books · radial | 751.04 | 751.07 | 759.54 | 751.07 |
| Abstracts · dot | 187.81 | 188.05 | 190.00 | 188.12 |
| Abstracts · radial | 188.57 | 188.57 | 190.54 | 188.57 |

Resetting learned penalties hurt the dot-start models, even though the separately trained fixed controls remained competitive. All book surnames appeared in earlier material and the abstracts span six journals. [Worked example, learning curves and intervals](learning-geometry/learned-rule/README.md) · [Course](../demo/results.html#learned-rule)

### How far does the trained scoring preference extend?

A full swap hurt on manuals and projects. **On projects, the first small move toward the other rule pointed toward lower loss for both decoders.** The inward slopes were −5.41 [−9.83, −1.22] for dot and −4.28 [−7.87, −0.62] for radial in millinats per target per unit of movement. Neither manual slope resolved. The halfway setting failed to beat both endpoints.

| Opened panel | Full swap cost for dot → radial | Full swap cost for radial → dot |
|---|---:|---:|
| Books | 2.12 [−2.29, 6.46] | 7.84 [1.95, 19.42] |
| Research abstracts | 13.86 [9.11, 18.36] | 17.93 [11.22, 31.35] |

The dot result on books left the joint log-loss test unresolved. Mean log rank passed separately. Top-one accuracy did not. These frozen swaps establish no winner between training rules. Costs are millinats per target at update 128. Both studies reused the same training trajectories and previously examined panels, each with 256 works and 150 targets per work. Approximate paired 95% intervals adjust separately for 160 slope-study tests and 324 external tests. [Evidence and controls](learning-geometry/rule-transfer/README.md) · [Visual explanation](../demo/results.html#rule-transfer)
### Which part of the optimizer correction helped?

Subtracting the mean score shift within each of 32 token frequency groups saved 54.72 / 56.43 millinats per target on manuals and 8.00 / 9.33 on projects, in dot / radial order, relative to the edited optimizer. On manuals the correction still cost 17.69 / 17.87 relative to ordinary training. These opened panels each contain 256 works with 150 targets, repeated at three endpoints. The correction needs an ordinary reference model. [Perplexity, paired intervals and derivation](learning-geometry/shift-geometry/README.md) · [Lean proof](learning-geometry/shift-geometry/proof/README.md)

### Can two models score similarly while depending on different computations?

Yes on these opened panels. At step 128, we froze each decoder and changed how it scored keys in both attention layers. Each preferred its trained rule on both panels for log loss and mean log rank. The joint top-one accuracy test failed.

| Panel | Native dot / radial PPL | Extra loss after dot → radial | Extra loss after radial → dot |
|---|---:|---:|---:|
| Software manuals | 763.62 / 762.78 | 12.20 [0.35, 24.19] | 31.90 [3.89, 112.90] |
| Research projects | 251.48 / 250.94 | 9.96 [5.82, 14.87] | 16.34 [8.38, 32.90] |

Costs are millinats per target. Each panel has 256 works and 150 targets per work. Approximate paired 95% intervals adjust for 324 comparisons over six starts, four orders and work families or project calls. The direct comparison between trained architectures remains unresolved. [Scores, head geometry and controls](learning-geometry/attention-swap/README.md) · [Interactive example](../demo/results.html#attention-swap)

### Did the decaying schedule help on held-out books and abstracts?

Yes against ordinary training and a reversed schedule. The four external comparisons with a constant increase were unresolved. The schedule leaves Adam’s memory untouched and uses only the training step. The table compares ordinary with scheduled perplexity after 31 updates. Each panel has 256 works and 150 targets per work, with six starts, four orders and three intervention times.

|Panel|Dot|Radial|Evaluation status|
|---|---:|---:|---|
|Software manuals|814.47 → 818.50|813.42 → 818.63|Opened, loss unresolved|
|Project descriptions|366.20 → 336.06|365.15 → 335.42|Opened, lower loss|
|Books|986.18 → 973.93|985.05 → 975.73|Held works, lower loss|
|Journal abstracts|395.06 → 367.94|393.47 → 366.85|Held works, lower loss|

The external panels reuse the same training trajectories. All 84 exploratory architecture comparisons and interactions were unresolved. [Absolute scores, uncertainty and journal sensitivity](learning-geometry/schedule-transfer/)

### Why did the optimizer change help projects and hurt manuals?

With the same edited starting weights and Adam history, we varied only the rule for choosing later step lengths. Using the native lengths instead of matching ordinary training saved 110.69 and 110.53 millinats per token on project descriptions, but cost 27.00 and 28.63 on software manuals, in dot and radial order. The direct source interaction passed for both scorers on these previously examined works. [Paired comparisons](learning-geometry/adam-schedule/source.md) · [Step-length derivation](learning-geometry/adam-schedule/) · [Length transplant](learning-geometry/adam-schedule/transplant.md)

### Did a development temperature fix the loss?

No. We fitted a separate temperature per endpoint on 1,024 Reuters and BillSum development works. Both models’ absolute perplexity rose on both evaluation sources. Each arrow compares ordinary training with the edit, and lower perplexity is better. The evaluation covers 256 works per source with 150 next-piece targets per work, three edit times and 24 fits per scorer.

|Source|Scorer|Raw perplexity|Calibrated perplexity|Calibrated loss saved, millinats per target|
|---|---|---:|---:|---:|
|Manuals|Dot|814.47 → 875.64|922.98 → 974.67|−54.49|
|Manuals|Radial|813.42 → 876.16|927.01 → 975.67|−51.17|
|Projects|Dot|366.20 → 339.58|384.24 → 353.97|82.08|
|Projects|Radial|365.15 → 339.03|383.81 → 353.44|82.44|

The correct piece rose in rank on manuals, but the gap to the average probability of the leading tokens widened. [Competition and tail contributions](learning-geometry/adam-schedule/competition.md) · [Worked example and proof](learning-geometry/rank-cost/)

### Does the optimizer effect transfer to unfamiliar documents?

**The primary test failed.** After 31 updates, shrinking Adam’s squared-gradient history improved the rank of the observed token on both sources. Loss rose on software manuals and fell on research project descriptions. Each row compares ordinary training with the history edit. Lower perplexity and higher top-one accuracy are better.

|Source|Scorer|Perplexity|Top-one accuracy|Loss saved in millinats per piece|
|---|---|---:|---:|---:|
|npm manuals|Dot|814.47 → 875.64|5.10% → 5.27%|−72.41|
|npm manuals|Radial|813.42 → 876.16|5.10% → 5.30%|−74.31|
|CORDIS projects|Dot|366.20 → 339.58|8.99% → 9.63%|75.48|
|CORDIS projects|Radial|365.15 → 339.03|9.01% → 9.65%|74.21|

Each panel has 256 fresh works and 150 targets per work. These small local models share the development experiment’s six starts, four orders and three edit times. [Adjusted intervals, accuracy correction and rank breakdown](learning-geometry/source-reversal/)

### Did the stronger probability correction beat a calibrated blend?

No. The anchored correction at exponent 1.2 saved 16.35–16.84 millinats per piece over its own inverse but cost 197.77–209.83 versus ordinary blending across both scorers and both opened panels. The mathematical guarantee applies only to the first comparison. Each of RFC and CORDIS contributed 1,024 previously examined works. [All 144 contrasts and scope](learning-geometry/source-reversal/tilt.md)

### When does keeping Adam’s edited history help?

At one update we shrank the stored average of squared gradients to 1.96% of its prior value. We matched that update’s adaptive length to ordinary training. Starting with the same edited weights, one copy kept the edited history and another recovered ordinary history. Positive numbers show the loss saved by keeping the edit after 31 further updates, in millinats per piece.

|Later step lengths|Dot|Radial|
|---|---:|---:|
|Free|45.71 [33.40, 54.64]|45.76 [36.56, 56.01]|
|Matched to ordinary|−29.64 [−34.43, −25.85]|−28.63 [−34.30, −23.13]|
|Difference in effects|75.35 [63.67, 84.64]|74.40 [64.66, 83.81]|

The 36-comparison adjustment covers six starts crossed with four batch orders. Each fit averages 32 previously examined Reuters and BillSum windows, eight prefix lengths and edits at updates 33, 65 and 97. The result identifies sensitivity to the step-length rule. A checked quadratic counterexample shows why the measured gains alone cannot rank the initial downhill slopes. [Explore the trajectories](../demo/adam-steps.html) · [Results and adjusted intervals](learning-geometry/step-length/) · [Lean proof](learning-geometry/step-length/proof/)

### Does the adapter result survive recalibration?

With separate development temperatures, removing the average vocabulary shift saved 3.09 and 3.15 millinats per target on RFC and 2.25 and 2.31 on CORDIS, in dot and radial order. Both length-matched controls preserved the loss advantage over the original adapter. In the broader test 62 of 80 comparisons resolved positively and 18 were unresolved. All eight comparisons against whole-backbone training were unresolved. The opened panels and denominators match the component study below. [Calibration controls and figure](learning-geometry/step-length/centering.md)

### Which part of the adapter improved prediction?

Removing the development-average vocabulary bias improved the rank-eight adapter in all four comparisons at a common temperature. Savings in millinats per target were 4.07 for dot and 4.08 for radial on RFC, and 2.91 and 2.95 on CORDIS. Each previously examined panel contained 1,024 works with 150 targets each. Six initializations crossed with four data orders. The full adapter’s gain over bypass remained unresolved on CORDIS, so the joint test failed. [Component plot, controls and adjusted intervals](learning-geometry/radial-replication/inverse-limits/components.md)

### What can we guarantee from the existing scores?

On 192 previously scored fit and source combinations the inverse correction saved at least 81.596 millinats per token over raw prediction. A sharp second-moment bound implies that increasing the correction exponent from 1 to 1.2 saves at least another 4.19 millinats on the same labels. This is a mathematical consequence of those observations. It supplies no fresh transfer evidence or advantage over calibrated blending. [Derivation and compiler audit](learning-geometry/radial-replication/inverse-limits/) · [Interactive example](../demo/inverse-limits.html)

### How much does Adam’s history matter at matched step lengths?

After 512 common updates we kept or cleared each Adam average. For the next 128 updates we matched the global adaptive length to intact AdamW within each order. After another 384 ordinary updates, we scored the same 1,024 previously examined PNNL reports. The entries are calibrated negative log likelihood in nats per target, averaged over 12 starts and two orders.

| Scorer | Clear both | Keep squared only | Keep gradient only | Keep both |
|---|---:|---:|---:|---:|
| Dot | 5.01365 | 5.01266 | 5.01941 | 5.01015 |
| Radial | 5.00691 | 5.00585 | 5.01257 | 5.00325 |

Keeping the gradient average helped when the squared-gradient average was retained and hurt when it was cleared. The primary head-stability comparison remained unresolved. The [paired study](learning-geometry/radial-replication/matched-history/RESULTS.md) reports uncertainty and the limits of length matching.

In a separate [development probe](learning-geometry/radial-replication/prediction-motion/RESULTS.md), rescaling only the squared-gradient history moved predictions most on average. Rescaling both moved them further per unit of squared adaptive length. This measures a change in probabilities without using answer labels. The [finite-step proof](learning-geometry/radial-replication/prediction-motion/proof/README.md) explains exactly which changes matter.

### Which early gains traveled to a different training mix?

The same 1,024 PNNL reports supplied both 128-update evaluations. Each score averages over six starts and four orders. The table reports calibrated perplexity. Lower is better.

| Scorer | Ordinary | Rescale both once | Second only | Frozen schedule | Constant | Reversed |
|---|---:|---:|---:|---:|---:|---:|
| Dot | 249.00 | 238.43 | 236.79 | 240.11 | 240.90 | 244.41 |
| Radial | 248.78 | 238.01 | 237.17 | 239.87 | 240.66 | 244.18 |

The one-time intervention and frozen schedule each improved over ordinary training. The schedule beat its reversal but its advantage over the constant remained uncertain. This early result leaves final performance unresolved. [Data and controls](learning-geometry/radial-replication/step-transfer/RESULTS.md) · [Timing test](learning-geometry/radial-replication/step-schedule/RESULTS.md)

Two mechanism checks limit interpretation. Clearing the squared-gradient average alone caused extreme updates in all 48 cases of the [moment crossover](learning-geometry/radial-replication/moment-crossover/RESULTS.md). On RFC and CORDIS, the [blend decomposition](learning-geometry/radial-replication/blend-attribution/RESULTS.md) found that curvature contributed more than the initial-share term for both scorers. Learned specialization remains unconfirmed.

### Does the training context transfer to new web families?

On 307,200 targets from 2,048 screened C4 families, context-dependent training improved equal blends on both loss and log rank against ordinary, frequency-only and shuffled controls for both scorers. Top-one accuracy did not clearly improve over ordinary training. These predictions used a fixed count table. Count alone reached 171.62 perplexity.

| Scorer | Blend perplexity, ordinary → full | Standalone perplexity, ordinary → full | Blend loss saved in millinats |
|---|---:|---:|---:|
| Dot | 141.77 → 140.46 | 196.71 → 200.78 | 9.28 [8.19, 10.71] |
| Radial | 141.49 → 140.22 | 196.58 → 200.95 | 9.02 [8.04, 10.18] |

[All intervals and controls](learning-geometry/radial-replication/web-transfer/RESULTS.md) · [Why mixing can help without specialization](learning-geometry/radial-replication/blend-gain/README.md)

### What carried the early optimizer effects?

On RFCs, coupled step-length exchange saved 40.05 and 39.04 millinats per token at update 128 for dot and radial. On PNNL, restoring stored averages reduced sensitivity to batch order more than restoring the step counter did. Both experiments used previously studied panels. [Step lengths](learning-geometry/radial-replication/length-exchange/RESULTS.md) · [Counter and moments](learning-geometry/radial-replication/clock-test/RESULTS.md)

### Does training order matter less after a warm start?

Trained weights reduced changes in head contributions more than restoring Adam history alone. On 1,024 previously studied PNNL reports, restoring history at initial weights reduced variance across two training orders by about two-thirds for both scorers. Average loss savings were uncertain. With trained weights, restoring history saved 1.08 and 1.24 millinats per target. These are paired diagnostics across 12 starts. [Head sensitivity](learning-geometry/radial-replication/order-state/RESULTS.md) · [Quality and perplexity](learning-geometry/radial-replication/order-state/quality.md) · [Step-counter proof](learning-geometry/radial-replication/adam-clock/README.md)

### Does shrinking Adam’s stored moments improve prediction?

On 1,024 previously examined RFCs, the intervention after update 32 improved calibrated loss and log rank for both scorers at 128 and 512 updates. At 4,096 updates the evidence was inconclusive. The table shows ordinary → rescaled perplexity across six starts and four orders. [All scores and adjusted intervals](learning-geometry/radial-replication/moment-scale/RESULTS.md)

| Scorer | 128 | 512 | 4,096 |
|---|---:|---:|---:|
| Dot | 373.96 → 358.04 | 193.50 → 191.86 | 158.40 → 157.96 |
| Radial | 375.24 → 359.58 | 193.75 → 192.13 | 158.03 → 157.68 |

On 1,024 previously analyzed PNNL reports, later shuffles had less influence after 384 common updates. Earlier shuffles left increasingly different head contributions while the change in prediction sensitivity remained uncertain. [Paired interaction](learning-geometry/radial-replication/order-persistence/RESULTS.md) · [Why sorting guarantees some alignment](learning-geometry/radial-replication/head-wedge/README.md)

### Equal-entropy lookup training

On 512 fresh synthetic queries per start, keeping four patterns per question and removing information about the target from the distractors raised all-pattern success from 41.27% to 92.22% for shared dot and from 47.53% to 94.49% for split. These are separate readers from the pretrained models. [Exact information calculation, matched controls and transfer](learning-geometry/radial-replication/conditional/README.md)

### Can the reader survive all 16 value assignments?

On 512 synthetic queries per start, independently varying four bits raised all-pattern success from 50.78% to 92.99% for shared dot and from 56.49% to 94.20% for split. The 1.21-point split lead [0.49, 1.96] missed the five-point threshold. A fixed name matcher solved every query. Both readers used dot attention with supplied character and record boundaries. [32 paired starts, proof and controls](learning-geometry/radial-replication/polarity/README.md)

### Character sequence transfer

Both two-block causal decoders solved 0/512 held queries across all 16 assignments in every fit. After independent-target training, dot reached 68.71% individual accuracy and radial 69.62%, against 68.75% for a majority guess. Both always chose the majority on untied assignments. [Response heatmap and loss](learning-geometry/radial-replication/sequence/README.md)

### Last-letter collisions in sequence lookup

With every assignment and question covered in training, grouped dot and radial readers reached 96.6% individual accuracy on new names. Making the requested ending ambiguous reduced all-pattern success from nearly 100% to 8.08% and 7.83%. Removing the ambiguity restored 100% for both. The intervention reused the panel where the association was found. [Paired edits, controls and learning curves](learning-geometry/radial-replication/ending/README.md)

### When to combine adjacent pieces

Mixing two adjacent tokens only at positions selected by a fragment rule saved 0.059–0.200 nats per token relative to mixing them everywhere. Both dot and radial improved on every start across four previously examined sources. Accuracy sometimes declined even when loss improved. Longer ordered summaries failed to beat selective two-piece mixing consistently. [Controls, scores and formal inverse](learning-geometry/radial-replication/local/README.md)

### Where the timing preference develops

On 512 previously examined articles each from XSum and arXiv, both decoder families showed sustained opposite timing preferences by update 128. At update 1,024 the reader, comprising all parameters outside the token embedding table, received 93.7–93.9% of the preference gap under paired swaps. This measures sensitivity to input timing, not a percentage improvement in perplexity. [Learning curves, native losses and swap tests](learning-geometry/radial-replication/piece-learning/README.md)

### Which reader components carry the preference?

On the same opened 512 rows per panel and nine paired starts, feedforward layers received 75.7–78.6% of the reader timing preference gap at update 128. The 1,024-step swap failed its damage check. Joint interpolation assigned 81.39–84.60% to feedforward layers along one path and cleared all 120 interior mean checks. These shares describe preference shifts, not perplexity improvements. [Results, checks and Lean counterexample](learning-geometry/radial-replication/piece-credit/README.md)

### Restricting updates and marking local mixtures

Freezing half of the feedforward weights reduced the learned timing preference gap by 0.058–0.075 nats per target compared with full training. Freezing the same number of attention weights increased the gap, but ordinary prediction moved in opposite directions across XSum and arXiv. All eight planned comparisons passed on the opened 512-window panels. [Intervals and scores](learning-geometry/radial-replication/piece-acquisition/README.md)

On the full 2,048 windows per panel (307,200 targets each), adding a learned indicator reduced arXiv perplexity from 159.53 to 157.21 for dot and 159.10 to 156.92 for radial. Both beat the matched sham there. Only five of eight contrasts passed overall. [Accuracy, perplexity and controls](learning-geometry/radial-replication/piece-acquisition/flag/REPORT.md) · [Removal test](learning-geometry/radial-replication/piece-acquisition/history/REPORT.md)

### Timing replication with intact patterns

On 2,048 additional arXiv articles, a learned marker for the existing two-piece mix reduced dot perplexity from 155.69 to 153.48 and radial from 155.22 to 153.13. Both beat the whole-pattern shuffle. Both passed the test of earlier context and remaining gain on inactive positions. Another 2,048 XSum articles failed the common consistency rule. Each source contributed 307,200 targets per start. The nine training starts were reused. [Full results](learning-geometry/radial-replication/piece-replication/README.md)

### Does predictive uncertainty help choose a mixture?

Across RFC and CORDIS, an entropy and disagreement gate improved average log rank while worsening log loss against one fitted weight for ordinary training. Anchored training still improved both measures against the two matched gated controls for dot and radial. No architecture win follows. [Scores and transfer bounds](learning-geometry/radial-replication/prefix-gate/RESULTS.md)

### Does an early change to Adam history improve final predictions?

At update 128, importing confidence-weighted history saved about 32 millinats per token for both scorers, yet rolling the weights onto other windows saved roughly 6 more. No clear benefit remained at update 4,096. [Results and audit](learning-geometry/radial-replication/adam-history/RESULTS.md) · [Scores](learning-geometry/radial-replication/adam-history/scores.csv)

### Which Adam moment carries the continuation penalty?

Importing both moments raised the extra cost of continuing weighted training by 72.65 millinats per target for dot and 70.90 for radial. Neither moment dominated both probability and rank. Changing the inherited parameters also changed the relative contributions. [Results and audit](learning-geometry/radial-replication/adam-moments/RESULTS.md) · [Scores](learning-geometry/radial-replication/adam-moments/scores.csv)

### When do the same batches leave a stronger trace?

After 384 common updates the earlier shuffle changed relative head roles more in all 12 starts for both scorers. The immediate joint test was unresolved. [Results and audit](learning-geometry/radial-replication/order-age/RESULTS.md)

### Could the heads simply have traded places?

Even choosing the best relabeling per report left a larger persistent response to earlier shuffles. This is a post hoc diagnostic. [Results and audit](learning-geometry/radial-replication/order-permutation/RESULTS.md)

### Where does the difference survive?

After optimal per-report matching, changes in spread accounted for 74.89% of the centered gap for dot and 75.95% for radial. Exploratory on the same PNNL reports. [Results and audit](learning-geometry/radial-replication/order-geometry/RESULTS.md)

### Do early gains require token-specific weights?

One scalar from a training pilot beat displaced token weighting at 128 updates and matched it at 512 under the prespecified tolerance. This comparison ends at 512 updates. [Results and audit](learning-geometry/radial-replication/history-scale/RESULTS.md)

### Did the exact population inverse work on trained checkpoints?

Correcting the anchored model helped against its raw predictions, but cost 31–38 millinats relative to applying the same correction to ordinary training. The calibrated ordinary blend did better still on both previously examined panels. No promotion. [Results and audit](learning-geometry/radial-replication/partner-test/RESULTS.md)

### Does matching the count score to its context matter?

On RFC and CORDIS, training with the correct context beat frequency-only and shuffled controls for the equal blend. Versus ordinary training, the blend saved 6–11 millinats per token while standalone prediction cost 22–33 more. Top-one gains remain unresolved. [Paired results](learning-geometry/radial-replication/count-context/RESULTS.md) · [Perplexity, accuracy, MRR and log rank](learning-geometry/radial-replication/count-context/scores.csv)

### Why does the gate improve rank but hurt log loss?

The gate raised the average concentration cost on both opened panels for both scorers. Targets that rose in rank but lost probability accounted for about 4–5% of observations. The larger positive loss contribution came from targets that fell in rank. Against the fixed blend, added loss in millinats per target was 11.04 for dot and 11.95 for radial on RFC, and 3.49 and 4.04 on CORDIS. [Paired results](learning-geometry/radial-replication/gate-rank/RESULTS.md) · [Worked example](https://www.raulv.dev/KAM/rank-loss.html)

### Does early order still matter with a flat first pass?

Shuffling the first 128 intact batches changed final relative head roles more than shuffling the next 896 on average for both scorers under a constant first-pass learning rate. Early direction did not consistently predict final suppression sensitivity. Clean final NLL on the opened PNNL panel was 4.88994 for dot and 4.87783 for radial. These descriptive means do not establish a scorer advantage. [Results and audit](learning-geometry/radial-replication/flat-order/RESULTS.md) · [Explore the heads](https://www.raulv.dev/KAM/head-paths.html#flat)

### What if every batch stays intact?

With every batch held intact, changing the first 128 batches shifted relative head roles more than changing the next 896. Both scorers passed the attention and suppression tests. All 24 scorer-by-start comparisons agreed for attention and 23 of 24 agreed for loss sensitivity. The two scorers share starts. [Intact-batch results](learning-geometry/radial-replication/batch-order/RESULTS.md)

### When does the order of examples matter?

Reordering the first 128 batches changed relative layer-two head roles more than reordering the next 896, even after a shared second pass. Both scorers passed the remote-attention and loss tests. Early attention changes did not reliably predict later suppression costs for radial scoring. [Head measurements and proof](learning-geometry/radial-replication/head-order/RESULTS.md)

### Can one mixture weight replace the change to training?

On 1,024 RFC abstracts and 1,024 CORDIS projects, training the network to contribute to a count blend improved blended loss for both dot and radial scoring. The fixed equal blend beat the best single weight for ordinary training in all 96 paired comparisons, even giving ordinary training the test answers for weight selection. The standalone network got worse. The extra benefit for radial over dot remains unresolved. [Perplexity and scalar bounds](learning-geometry/radial-replication/blend-bound/RESULTS.md)

### Can a tiny change predict a larger one?

On 1,024 CORDIS projects, the initial slope ranked two ways of transferring hidden states in the wrong order for cancellation. Adding one measurement from each direction cut midpoint error by 94.0% for the fitted map and 92.5% for scrambled axes on individual projects. This replicated the geometry of the edit across sources. It establishes no improvement in language modeling. [Project scores and interpolation bounds](learning-geometry/radial-replication/shape-transfer/RESULTS.md)

### Is a correct probability optimum enough?

Matching uniform smoothing on predictions and targets preserves the true probability optimum. On 1,024 RFC abstracts it raised standalone perplexity from 156.54 to 178.11 for dot and 177.13 for radial. Mixing in ordinary loss reduced the harm. Neither rule passed the prediction test. [Scores and exact gradient geometry](learning-geometry/radial-replication/proper-score/RESULTS.md)

### Can ordinary training undo a bad start?

On 1,024 RFC abstracts, weighting after update 32 raised standalone perplexity from 156.54 to 538.57 for dot and 542.77 for radial. Weighting the first 32 updates alone gave 158.98 and 158.41. The two periods compounded each other’s cost. Full recovery remains unresolved. [Schedule comparison](learning-geometry/radial-replication/training-switch/RESULTS.md)

### Which heads will matter at the end of training?

Across 1,024 PNNL reports and 1,024 CORDIS projects the planned update-32 test failed. At update 128 both scorers identified a second-layer head whose later loss rose more than its neighbors’ when we removed access to older tokens. On CORDIS, matching the size of value exchanges reduced the gap between extreme heads from 75.68 to −3.20 millinats for dot and 82.12 to 1.54 for radial. [Head geometry and transfer](learning-geometry/radial-replication/head-orders/README.md)

### Does confidence weighting need real counts to fail?

On 1,024 previously studied RFC abstracts, keeping half the ordinary training signal improved blended perplexity in all 24 paired fits per scorer, from 123.89 to 122.52 for dot and 123.56 to 122.17 for radial. Both standalone models worsened, and a separate control showed that confidence weighting could hurt even with a uniform reference. [Interventions, scores and proof](learning-geometry/radial-replication/training-reference/README.md)

### What happens if we reverse the edit?

On 1,024 previously studied PNNL reports, reversing an equal-length edit exposed two effects in the second-layer head that looked back most. Moving either way had a positive average cost, but moving toward the donor cost less than moving away. Only dot showed a clear difference in that asymmetry between heads. Neither scorer showed a clear difference between heads in the average cost. [Interventions, scores and proof](learning-geometry/radial-replication/head-reversal/README.md)

### Why do gains cancel across readers?

On 1,024 previously studied PNNL reports, fitting a coordinate map helped one reader and hurt the other in 95 of 96 paired fits relative to swapping states directly. At full strength 91.5% of the combined absolute change canceled, versus 40.0% with scrambled axes. At the starting point the slopes predicted the opposite ordering. A local linear explanation failed the full test. [Interventions, scores and proof](learning-geometry/radial-replication/reciprocal-edits/README.md)

### What happens when both heads move the same distance?

On 1,024 previously studied PNNL reports, swapping older values in the less local second-layer head cost 63.92 more millinats per target for dot and 72.02 more for radial than in the most local head. Equalizing the sizes of the changes reversed the dot gap to −6.70 and left radial unresolved at −1.78. Blocking older text still hurt the less local head more in both models. [Interventions, scores and proof](learning-geometry/radial-replication/head-matching/README.md)

### Does the count blend transfer?

On 153,600 targets from 1,024 new journal abstracts, a fixed equal blend reached 84.74–85.09 perplexity versus 104.31 for counts and 109.55–110.49 for the neural models. All four blends beat both inputs on loss, rank and top-one accuracy. Signed training improved neural loss and rank for both scorers. After blending, neither scorer passed the combined test for a signed advantage. [Journal breakdown, results and proof](learning-geometry/radial-replication/journal-mixture/README.md)

### What if the model trains for the mixture?

Training with a count table hurt the very blend it was meant to improve. On 153,600 targets from 1,024 previously studied RFC abstracts, dot perplexity rose from 123.89 to 137.50 and radial from 123.56 to 137.49. Both lost in every one of 24 paired fits per scorer. Keep ordinary training and combine predictions afterward. [Training curves, results and proof](learning-geometry/radial-replication/mixture-training/README.md)

### Which heads use older information?

In the second layer of the recency-biased models, exchanging older values across reports raised loss by 69.18 versus 5.25 millinats per target for the least versus most local dot heads. Radial costs were 78.23 versus 6.21. Removing older keys from all three second-layer heads also hurt both models. The evidence supports different roles for heads in these trained models. It does not establish a radial advantage. [Interventions, scores and proof](learning-geometry/radial-replication/distant-values/README.md)

### Can rotation make one model read another?

A fitted rotation or reflection reduced first-layer state error in all 96 paired fits. Mean squared error fell by 21–26% across settings. None of the four settings passed the test for improved prediction transfer. In an exploratory check, alignment helped one reader and hurt the other in 95 of 96 pairs. These fits reuse the same 1,024 PNNL reports, starts and training orders. [Alignment, spectra and proof](learning-geometry/radial-replication/state-alignment/README.md)

### Does signed training still help after adding counts?

On 1,024 RFC abstracts, all four equal-weight mixtures beat both ingredients on log loss, log rank and first-choice accuracy. Signed dot perplexity fell from 155.42 to 123.74 and accuracy rose from 13.35% to 15.04%. Counts alone scored 162.44 and 14.64%. Adding counts reduced the signed-training advantage for both scorers. The remaining difference was uncertain. These 153,600 targets were previously examined. [Mixture scores and proof](learning-geometry/radial-replication/count-mixture/README.md)

### Why can more context hurt?

Giving the latest three positions priority reduced plain full-prefix perplexity from 145.36 to 136.32 for dot and 144.57 to 134.51 for radial on PNNL. Three-position attention still won at 125.98 and 125.67. Both scorers beat an equally sized spread control. The correction recovered part of the loss without establishing a shared signed-training gain. [Context scores and proof](learning-geometry/radial-replication/recent-prior/README.md)

### Does a first-layer state carry the gain?

On 1,024 PNNL reports, allowing negative current-token weights only in the second layer during training improved next-token predictions in all four settings. Transplanting first-layer states into a model trained with nonnegative weights passed every transfer check only for width-192 dot attention. It saved 1.716 millinats per target (adjusted interval 0.363 to 3.384), compared with 6.220 for the whole model. Tests used 153,600 targets and 24 paired fits per setting on an already studied panel. [State swaps and paired tests](learning-geometry/radial-replication/state-transfer/README.md)

### What happens after two more training passes?

On 153,600 held-out targets from 1,024 RFC abstracts, signed training beat both controls for both local scorers after two passes. At four passes, local dot still passed, while local radial’s rank advantage over plain attention was uncertain. No shared full-prefix win or change in the training effect was established. Four-pass local dot reached perplexity 155.42 with signed training versus 156.54 when clamped throughout. A two-token count reference had higher perplexity (162.44) but better top-one accuracy (14.64% versus 13.35%). [RFC scores, learning curves and checks](learning-geometry/radial-replication/rfc-budget/README.md)

### Does the training gain depend on the attention window?

The improvement from signed training did not reliably carry over to full causal attention. On the same 1,024 PNNL descriptions, the estimated savings over clamped training fell from 4.79–6.95 to 0.48–2.77 millinats per target. All four full-prefix loss intervals included zero. Neither scorer cleared the joint loss and rank criteria at either width. The smaller point estimates suggest a role for attention range, but the joint test for a change in benefit remained unresolved. [Paired results and layer geometry](learning-geometry/radial-replication/full-causal/README.md)

### Which layer benefits from signed training?

On the same 1,024 PNNL reports, we compared 384 fits at common clamped inference. Allowing negative current-token weights in layer two during training saved 4.48–6.37 millinats per target across both widths and both scoring rules. The layer-one effect remained unresolved. With only one layer allowed to subtract, layer two won on both loss and rank at width 192. At width 384 it won on loss while the rank comparison remained uncertain. [Layer, pass and next-token analyses](learning-geometry/radial-replication/layer-interventions/README.md)

### Does the gain survive a wider model?

On 1,024 new Pacific Northwest National Laboratory report descriptions, allowing the model to subtract the current token during training improved predictions even after we removed that option at evaluation. At 1.71M and 5.19M parameters, perplexity fell by 0.48–0.69% relative to equally sized models trained with nonnegative weights. Both dot and radial attention also beat their plain local controls on loss and correct-token rank. The evidence supports a training effect shared across scorers. Whether it grows with width remains unresolved. [Scores, confidence intervals and sources](learning-geometry/radial-replication/width-transfer/README.md)

### Which part of signed training matters?

On the previously scored World Bank papers, the gain followed signed values during training across both attention rules and both inference settings. Even with negative weights clamped at inference, ordinary signed training saved 1.94 millinats per token for dot and 2.01 for radial versus training with the clamp. The effect of changing the backward rule depended on the forward values. Clamping both layers after training caused no clear loss increase. [Scores, confidence intervals and sources](learning-geometry/radial-replication/jacobian/README.md)

### Does subtracting the current token help?

On 1,024 fresh World Bank abstracts, signed current-token training lowered perplexity from 101.82 to 101.52 for dot and from 101.70 to 101.39 for radial. Both beat a learned bias and a model trained with negative weights clamped to zero. Removing negative weights one layer at a time after training caused no reliable loss increase. The prediction gain transferred. The proposed explanation remains open. [Scores, confidence intervals and sources](learning-geometry/radial-replication/subtract/README.md)

### Can a model learn how far to move from local attention?

By update 128, all 288 full-context coefficients were positive and all 288 current-token controls were negative. Full-context gates lost to local dot and their matched controls in every paired fit. The current-token control unexpectedly improved on its own local baseline in all 24 pairs for both architectures and panels. That exploratory gain was small, about three millinats per target. [Scores, confidence intervals and sources](learning-geometry/radial-replication/signed-gate/README.md)

### Does the original prefix help?

With the last nine inputs fixed, replacing earlier text with another document raised average loss across full dot and radial by 26.80 millinats per target on grants and 7.15 on meetings. The original prefix helped both loss and rank in the joint test. Radial showed a larger benefit on grants alone. Local controls remained identical. Local training still gave lower loss on these same targets. [Scores, confidence intervals and sources](learning-geometry/radial-replication/prefix/README.md)

### How much context does radial need?

Training with a short window lowered perplexity in all 24 paired runs for each architecture on each panel. On grants, dot improved from 147.99 to 128.44 and radial from 146.69 to 128.49. On meetings, dot improved from 163.26 to 127.36 and radial from 158.70 to 126.79. Radial lost less ground than dot when both used full context. That difference passed the registered test for loss and rank. A short-window radial advantage across both panels remains unresolved. [Scores, confidence intervals and sources](learning-geometry/radial-replication/context-cross/README.md)

### Does radial contribute beyond a second dot model?

Combining counts, dot and radial lowered perplexity from 120.94 with counts alone to 98.48 on grants, and from 109.51 to 93.84 on meetings. Replacing radial with a second dot fit gave 98.60 and 94.18. The extra radial gain cleared the adjusted interval on meetings only. The joint test remains unresolved. [Scores, confidence intervals and sources](learning-geometry/radial-replication/increment/README.md)

### When does shuffling change the gap?

Reordering 384 batches early changed the final loss gap between radial and dot 18.5 times as much as the same relative shuffle late on grants and 13.9 times as much on meetings, measured by root mean square displacement. The scheduled learning rate averaged 10.72 times higher early. The result measures sensitivity under this schedule. [Scores, confidence intervals and sources](learning-geometry/radial-replication/batch-shuffle/README.md)

### What changes when the batches are shuffled?

With ordinary next-token training, radial attention lowered calibrated perplexity from 147.99 to 146.69 on grant objectives and from 163.26 to 158.70 on city meetings. Both loss and correct-token rank improved on both panels in 20 of 24 pairs. Six new starts crossed with four batch orders passed the registered test on these previously evaluated texts. [Scores, confidence intervals and sources](learning-geometry/radial-replication/training-order/README.md)

### Does radial attention transfer to grant writing?

A two-token count model led on 1,024 fresh grant objectives with perplexity 120.94. With early count guidance, radial attention beat matched dot attention in all nine starts on loss and rank, lowering calibrated perplexity from 145.14 to 143.11. The ordinary-training comparison remained inconclusive. [Scores, confidence intervals and sources](learning-geometry/radial-replication/grant-objectives/README.md)

### What changes when the cutoff moves?

On 533 previously scored meetings, ordinary radial training saved 21.48 millinats per target over dot. The apparent 1.97 millinat penalty below the answer became a 4.33 millinat saving when we averaged over two fixed lists. Choosing either model’s list alone gave opposite conclusions. Total loss stayed the same under every accounting rule. [Scores, confidence intervals and sources](learning-geometry/radial-replication/fixed-set/README.md)

### Does the gain survive ordinary training?

With ordinary next-token training, radial attention lowered calibrated perplexity from 161.93 to 158.49 on 533 previously scored meetings. Both loss and correct-token rank improved in all nine paired starts and in both city averages. Early count guidance helped both models. Whether it helped radial more remains unresolved. [Scores, confidence intervals and sources](learning-geometry/radial-replication/teacher-removal/README.md)

### Does radial training transfer to new city governments?

Across 533 previously unscored Seattle and Long Beach meetings, full radial attention lowered calibrated perplexity from 157.68 to 153.66 and improved the rank of the correct token. Both measures favored radial in both cities and in eight of nine starts. The training interventions did not identify a decisive layer or establish that differentiating the key length penalty caused the gain. [Scores, confidence intervals and sources](learning-geometry/radial-replication/city-transfer/README.md)

### Is sensitivity specific to radial attention?

Both decoders moved token probabilities much more than controls of the same size. On five text sources the sensitivity ratio was 15.38 for dot and 12.22 for radial. The paired comparison did not establish a difference. With changes sized on separate calibration windows, adjusting confidence saved 18.12 micronats per target in the radial model versus 0.87 for its first-layer key update. Confidence adjustment left every token ranking unchanged. [Scores, confidence intervals and sources](learning-geometry/radial-replication/fisher-dot/README.md)

### How much do token probabilities move?

The difference between two first-layer updates moved token probabilities 7.89 times as much as a matched control on the ordinary training path and 6.94 times as much on the reflected path, measured by symmetric KL. The difference was only about one billionth of a nat per target. Including the penalty derivative lowered average prediction loss in five of nine starts on one path and four of nine on the other. [Scores, confidence intervals and sources](learning-geometry/radial-replication/gradient-fisher/README.md)

### Does AdamW erase the difference?

AdamW momentum reduced the directional gap between two candidate updates by 82% on the ordinary path and 84% on the reflected path. Their absolute separation grew slightly on both paths. The optimizer made the arrows point in more similar directions while preserving a measurable difference in where they ended. [Scores, confidence intervals and sources](learning-geometry/radial-replication/gradient-adam/README.md)

### Do large turns survive aggregation?

In the first layer, the key penalty turned 41.0% of gradients by more than 45° under ordinary training and 72.8% after training with reflection. Those keys carried 38.2% and 63.3% of squared gradient length, yet received 35.7% and 36.3% of attention. The change survived aggregation into shared weights in all nine paired starts. The earlier prediction tests found no consistent advantage across domains. [Scores, confidence intervals and sources](learning-geometry/radial-replication/gradient-turns/README.md)

### What happens when the gradient turns?

In the first layer, neither gradient direction nor length consistently improved prediction across text, speech and textbooks. Reversing the component along the key changed how the model learned. The two candidate gradients grew less aligned. Only one of 42 comparisons cleared the adjusted test, a rank advantage on text for the original gradient over reflection. The corresponding loss advantage remained uncertain. [Scores, confidence intervals and sources](learning-geometry/radial-replication/gradient-vector/README.md)

### Which layer learns from the key penalty?

On five text sources, training both layers with the key-length derivative lowered calibrated perplexity from 166.11 to 163.23. The second layer alone beat the first alone in all nine starts on loss and eight on rank. Neither municipal transcripts nor textbooks established a layer preference. None of the five comparisons passed across all three previously evaluated panels. [Scores, confidence intervals and sources](learning-geometry/radial-replication/key-gradient/README.md)

### Does radial attention use the part beyond a query shift?

Removing the nonlinear part of the radial score hurt predictions on all three panels. Compared with a disruption matched for attention change, only textbooks showed clear harm on both loss and rank. Adding the same kind of term to frozen dot attention hurt on every panel. The frozen edits leave the effect of training unresolved. The stronger cross-domain test failed. [Frozen interventions and proofs](learning-geometry/radial-replication/key-cost/README.md)

### Does the radial advantage transfer to textbook prose?

On 880 modules from seven OpenStax books, radial attention reduced calibrated perplexity by 1.6–2.1% versus matched dot attention across all four training objectives. It also improved true-token rank. Count guidance was the only objective with confirmed gains on both metrics across all three panels. Uniform smoothing gave the lowest textbook perplexity but ranked the correct token worse than count guidance. [Scores, confidence intervals and sources](learning-geometry/radial-replication/textbooks/README.md)

### When does a simpler training signal win?

Uniform smoothing lowered perplexity on the five-source text panel but ranked the correct token worse than count guidance. On municipal transcripts it lost on both measures. With radial attention, perplexity for uniform versus count guidance was 160.43 versus 163.23 on text and 175.12 versus 166.85 on speech. Correctly pairing the advice with its input beat shuffled advice on both measures in both decoders and panels. Both panels were previously examined. [Control experiments and Lean proof](learning-geometry/radial-replication/smoothing/README.md)

### Does the correct word move up the ranking?

On 616 held-out MeetingBank meetings, radial attention reduced calibrated perplexity from 171.67 to 166.85 under the same count teacher. The correct token also moved up in rank. Both effects passed on five previously examined sources and on these meetings. Without the teacher, radial won on meetings but the earlier final comparison was inconclusive. The teacher helped both decoders. These small-model results cover one new speech domain. [Training curves, municipal transfer and Lean proof](learning-geometry/radial-replication/ranking/README.md)

### Does the transfer gain survive confidence controls?

At equal parameter length, the update averaged over target pairings beat global temperature scaling. At equal KL cost on calibration text, temperature scaling won on both sets of windows for both decoders. Removing three confidence directions in Fisher geometry left an update that increased cross-source loss. Neither decoder passed the training criterion. [Training controls, scores and proof](learning-geometry/radial-replication/gradient-metric/README.md)

### Which part of a vocabulary update transfers?

Matching each next token to its own context helped on new windows from the same source. On other sources, a step using the average gradient over all target pairings saved more loss. The reversal appeared in both decoder families on two sets of windows. Updating only mean token frequencies explained part of the cross-source gain. The larger contribution came from how the model’s existing predictions varied with context. [Training controls, scores and proof](learning-geometry/radial-replication/gradient-parts/README.md)

### When does learning on one source help another?

At 2,048 updates, a small vocabulary-layer step on correctly paired text saved about twice as much loss on new windows from the same source as a step with shuffled targets. Across sources the ordering reversed on average for both dot and radial models. This exploratory result held across nine paired starts. Giving each donor gradient equal weight beat simple pooling only on Reuters with raw gradients. Neither balancing rule passed the transfer test. [Training controls, scores and proof](learning-geometry/radial-replication/gradient-map/README.md)

### Can removing source differences improve transfer?

Removing three of 192 hidden directions improved predictions on arXiv and hurt them on XSum across all nine starts for both decoder families. The removal equalized the four training sources’ hidden averages exactly in theory and to numerical precision in all 90 fits. Refitting after removal failed to beat simple controls consistently on omitted sources. Neither method qualified as a general correction. [Training controls, scores and proof](learning-geometry/radial-replication/centroid-removal/README.md)

### Can a prefix predict when hidden states will help?

The learned predictor gave the centered expert about 92% starting trust on both ACL Anthology abstracts and Wikipedia excerpts. Yet rare targets occurred in 0.37% of abstract positions and 1.67% of Wikipedia positions. On abstracts, simply carrying forward the first 32 tokens’ evidence beat the learned predictor in all nine starts for both architectures. On Wikipedia all five comparisons were inconclusive. Neither architecture passed the transfer rule. [Training controls, scores and proof](learning-geometry/radial-replication/prefix-trust/README.md)

### How quickly can a decoder learn to trust its state?

On books, updating trust after each observed token beat both predictors individually and their fixed equal blend for both decoder families. Dot perplexity fell from 210.11 with fixed blending to 209.54 with updates. Across nine previously examined sources and two architectures, updating beat fixed blending in 12 of 18 comparisons. Six were unresolved. Neither architecture met the full rule. Reuters and reviews still lost ground to odds alone, and the advantage over fixed blending was uncertain on manuals and reports. [Training controls, scores and proof](learning-geometry/radial-replication/posterior-trust/README.md)

### Can causal centering recover the signal?

For both dot and radial decoders, subtracting the state readout’s running average improved next-token predictions over the odds-only baseline on six of nine previously examined sources. It hurt on Reuters and reviews. BillSum was inconclusive. On manuals, dot perplexity fell from 620.71 to 612.77. Applying the same correction one token late erased enough of its value that the on-time version won 16 of 18 comparisons. Neither decoder passed the full transfer rule. [Training controls, scores and proof](learning-geometry/radial-replication/causal-centering/README.md)

### Can the decoder predict rare events from its state?

A linear readout of the hidden state ranked rare events better on validation news. Against a simpler adjustment of the decoder’s own odds, it improved predictions on books and project reports but worsened them on software manuals and BillSum. Both architectures showed this split. The simpler adjustment beat a shared offset in 14 of 18 comparisons. Product features earned no confirmed wins over the linear state readout. Neither learned state readout passed the transfer rule. [Training controls, scores and proof](learning-geometry/radial-replication/context-readout/README.md)

### Does a rare-token correction travel?

One rare-token adjustment fitted on news and medical text reduced loss on books, software manuals and project reports in both architectures. It beat global calibration alone, a random group of the same size and a continuous frequency adjustment in all six comparisons each. Collapsing whitespace roughly halved the savings on manuals and reports. The correction reallocates probability between rare and common tokens while preserving rankings within each group. The study establishes no advantage for radial attention over dot attention. [Training controls, scores and proof](learning-geometry/radial-replication/format-transfer/README.md)

### Which tokens drove the smoothing gain?

Fewer than 2.2% of targets accounted for more than the entire mean advantage of uniform smoothing over the aligned teacher on XSum, arXiv and C4. The teacher gained on the remaining targets in all ten source and model comparisons, with eight adjusted intervals excluding zero. A single development-fitted shift of rare-token scores reversed the overall winner on arXiv and C4 for both architectures. This localizes a probability allocation problem on five previously scored sources. It leaves generalization to new sources open. [Training controls, scores and proof](learning-geometry/radial-replication/rare-token-loss/README.md)

### When does teacher alignment matter?

Uniform smoothing during the first pass lowered final perplexity by 1.1–8.9% against hard labels across all ten comparisons. After fitting confidence on separate development documents, uniform smoothing beat the one-token teacher on XSum, arXiv and C4. The teacher won on Reuters and reviews. Both architectures showed this split. Aligned advice beat shuffled advice in eight calibrated comparisons but only two raw ones. These five previously evaluated sources support a source-dependent effect. Neither architecture met the full decision rule. [Training controls, scores and proof](learning-geometry/radial-replication/teacher-alignment/README.md)

### Can counts teach a standalone decoder?

After one full pass without the teacher, the standalone decoder still scored 1.2–3.0% lower perplexity than hard-label training in all ten comparisons. A simpler one-token teacher also won all ten. The two-token teacher cleared none of the ten comparisons against that simpler teacher and only two against shuffled instruction. The gain survives teacher removal on these five previously scored sources. Its cause remains open, and neither attention geometry qualified for promotion. [Training controls, scores and proof](learning-geometry/radial-replication/count-distillation/README.md)

### How much room is left for tuning the step?

A small step toward an article’s own forecast pointed in a useful direction in 74 of 80 comparisons. Taking the full step hurt in all 80. Even choosing the best step separately for each group after seeing the answers saved at most 0.00296 nats per target on average across the tested cases, about 0.30% in perplexity. Adjusted intervals placed 79 of 80 cases below the 0.005 threshold. This limit covers these two update directions on previously scored sources, with one step size shared by each group. [Hindsight limits and proof](learning-geometry/radial-replication/article-ceiling/README.md)

### How far should one article move the forecast?

The current article pointed in a useful direction in all 20 model and source comparisons. Using the article’s own estimate alone lost to pooling in all 20. A fixed quarter-step beat pooling in nine comparisons and beat a constant calibrated on earlier articles in only two. The best step on each measured loss curve lies strictly between the endpoints. Its value on new data is unknown. We tested 499,200 target positions on previously scored sources in simulated reading order. [Calibration and direction tests](learning-geometry/radial-replication/article-history/README.md)

### Does an article beat the average of its peers?

An article’s own history beat a single borrowed history in the previous experiment. Averaging the weights from 31 other articles beat the article’s own weight in all 20 whole-window comparisons. On Reuters, fitting separate weights for the beginning, middle and end improved predictions for all four decoder variants. No other source passed that position test. These comparisons use previously scored articles and diagnostic information from other documents. No adaptive rule qualified for fresh evaluation. [Donor comparison and proof](learning-geometry/radial-replication/article-dispersion/README.md)

### Can an article teach the decoder how to mix?

Earlier tokens carried information about how to combine the two predictors. Using the article’s own history beat borrowing a different article’s history in all 20 comparisons. Against a fixed 50/50 blend, the adaptive rule won four, lost twelve and was inconclusive in four. No decoder passed the full selection rule. These five previously scored sources support article-specific adaptation as a mechanism. They do not establish a general improvement in perplexity. [Article results, proof and audits](learning-geometry/radial-replication/article-weight/README.md)

### Which change helped the mixture?

Stronger smoothing improved the blend in all ten model–source comparisons at the original neural weight. Averaging both orders of change, refitting that weight on development articles gave back some of the gain in all ten. Both dot and radial decoders added value over smoothed counts. Full attention beat the short-window control in only one of ten tests with the same refitted weight and stronger smoothing. These five previously scored sources support complementary prediction at this scale. They leave the role of long-range retrieval unresolved. [Crossed results, derivation and audits](learning-geometry/radial-replication/count-cross/README.md)

### Should the decoder train on top of counts?

Training the decoder to correct counts won 0 of 30 comparisons with ordinary initialization and 0 of 30 from zero. On XSum the dot decoder raised the correct score by 0.0355 nats relative to the table average, but shifting the distribution cost 0.1133 nats. Perplexity rose from 122.29 to 132.18. Simply averaging probabilities reached 99.56. A learned blend beat a constant weight only on arXiv for both architectures, passing 2 of 6 tests across previously scored panels. Nine starts and 230,400 targets per source. No radial advantage established.

A 50/50 blend beat both components in all eight transfer tests. On Reuters, dot perplexity fell from 124.19 for the better component to 97.29. On movie reviews it fell from 155.10 to 124.43. The learned gate improved on a constant weight on reviews but hurt on Reuters in all nine starts for both architectures. Stronger smoothing with a refitted constant weight beat the original static blend in all four tests. These sources are new to this comparison and appeared in other KAM studies. [Transfer results](learning-geometry/radial-replication/count-tilt/transfer/README.md) [Correction results and formal verification](learning-geometry/radial-replication/count-tilt/README.md)

### Do counts and decoders complement each other?

A fixed 50/50 probability average beat both the two-token Witten–Bell table and its paired decoder in all 48 contrasts across 24 configurations. For local mixing with the marker, perplexity fell 18.6–27.8% versus counts alone. XSum reached 99.56 with dot and 98.65 with radial, arXiv 111.99 and 112.09, C4 158.08 and 157.46. Nine paired starts, 230,400 targets per source, previously scored windows. The result requires both models and does not demonstrate radial superiority or new-source transfer. [Mixture results, finite identities and audits](learning-geometry/radial-replication/count-blend/README.md)

### Fresh marker transfer

On 1,536 new windows per source from XSum, arXiv and C4, prefix-based two-token mixing plus a marker lowered perplexity 20.5–24.8% versus plain embeddings and 14.4–19.1% versus plain embeddings with the same marker. Both dot and radial passed on every source. The marker alone helped plain inputs more than mixed inputs. Radial beat dot in 3/9 direct tests. Nine paired starts, 9.83 million training targets per fit, 230,400 test targets per source. This is an input-representation gain at a fixed small training budget. In a separate post hoc comparison, two-token Witten–Bell counts beat both marked mixed decoders on XSum and C4. The arXiv gap was unresolved. [Source results, inverse bound and audits](learning-geometry/radial-replication/marker-transfer/README.md)

### The marker gradient

With the prefix marker exact throughout, adding supervision after update 256 increased XSum loss by 2.81–3.94 millinats per target in 4/4 matched dot and radial comparisons. On arXiv 0/4 passed. No early comparison passed across either source, although early-only supervision reduced the final marker vector length by 47–56% across the 18 paired starts. An equal-norm rotated control retained about 98% marker accuracy. No shared supervision penalty or radial advantage was established. Same previously scored 2,048 articles per source and 9.83 million training exposures per fit.

In 36 exact replays, both readers agreed in sign with the centered marker gradient on every batch after step 512. Mean projection ratios were 0.996 under supervision and 0.331 when detached. The squared-error guarantee covered 27,648/27,648 and 0/27,648 respectively. This diagnostic holds incoming gradients fixed. [Timing, gradient bounds and audits](learning-geometry/radial-replication/marker-gradient/README.md)

### Learning to use a marker

On 2,048 XSum and 2,048 arXiv articles already scored, supplying the exact prefix marker after block one reduced perplexity by 0.79–1.14% across dot and radial attention. Nine paired starts, 9.83 million training targets per fit. Exact access passed 12/12 comparisons. Predicted access passed 0/16 with a detached reader and 0/16 with backbone supervision. Early exact access more than doubled the final mean vector length versus predicting throughout but passed 0/12 prediction tests. Matched erasure retained 9,576/13,824 measurements and all 12 primary intervals included zero. No demonstrated radial advantage or fresh transfer. [Experiments, plots and audits](learning-geometry/radial-replication/late-gate/README.md)

### Sensitivity and distance

In six early CPU fits, supervision increased the KL effect of fully erasing the marker coordinate to 1.49–1.82× baseline. At the same physical distances along the whitening-defined axes, it produced only 0.51–0.54× the baseline response. The supervised states had farther to move. This compares output sensitivity, with no claim about accuracy. [Scale decomposition and proof](learning-geometry/radial-replication/sensitivity-scale/README.md)

### Coordinate paths

On six early CPU fits, the second block’s shortcut carried most of the response to erasing a marker coordinate. Editing only that path produced 95.1–100.9% of the full output divergence. Editing attention alone produced 0.13–2.09%. These are ratios of means over 64 positions per condition. No accuracy gain follows from the path attribution. [Path effects, sign control and proofs](learning-geometry/radial-replication/coordinate-paths/README.md)

### Spectral matching

On six early CPU fits, random controls matched local output sensitivity within a factor of 1.25 on 1/768 measurements. Spectral construction reached 768/768 within tolerance and 754/768 exact local matches. Of those 754, 585 stayed within tolerance for full-edit KL. A separate 54-fit GPU replay found 1.5–5.9% final coverage for the original random controls. These are intervention diagnostics, with no claim of improved prediction. [Experiments and finite proof](learning-geometry/radial-replication/spectral-controls/README.md)

### Coordinate erasure controls

One CPU start at 128 updates, 64 positions per source, dot and radial, three training conditions. Matching edit length and final radius succeeded for all 768 recipient measurements. Only one also matched local output sensitivity within a factor of 1.25. The causal comparison lacks coverage. [Proofs and CPU results](learning-geometry/radial-replication/coordinate-controls/README.md)

### Training-only timing supervision

On 2,048 XSum and 2,048 arXiv articles already scored, a learned vector marking when two embeddings were combined cut perplexity by 0.84–1.12% across dot and radial decoders. It passed all eight comparisons with baseline and shuffled input. Training the first block to identify the same event reached 98.7–99.8% probe accuracy and cleared zero of four baseline comparisons on next-token loss. Nine paired starts, 9.83 million training targets per fit. The benefit is shared across architectures. [Scores, proof and optimizer comparisons](learning-geometry/radial-replication/piece-aux/README.md)

### Protecting unseen continuations

Count models, 142 targets per window on previously examined panels. Direct / ordinary mixture / protected mixture perplexities were 195.03 / **181.90** / 187.17 on 216,124 BillSum targets and 211.61 / 211.24 / **207.49** on 290,816 C4 targets. One weight per method was selected on separate development windows. The common superiority test failed. Different boundary exclusions prevent direct comparison to the neural timing study. [Results and Lean step bound](learning-geometry/radial-replication/piece-risk/xpieceriskfit-v1/REPORT.md)

### Fresh articles and frozen input switches

On 2,048 new XSum and 2,048 new arXiv articles, immediate two-piece mixing reduced next-token loss by 0.243–0.254 nats relative to a one-token delay and by 0.232–0.260 relative to raw input. Both decoders passed. Switching only the current input to immediate mixing hurt readers trained on the delay. [All perplexities, accuracy, interventions and adjusted intervals](learning-geometry/radial-replication/piece-holdout/README.md)

### Does the timing of local mixing matter?

Delaying the fragment trigger one token raised loss by 0.243–0.279 nats per token across four opened panels and two decoders. The delay changed the number of mixes by at most one per prefix. Trigger onsets accounted for 22.8% of predictions and 68–70% of the total difference. [Paired intervals, controls and formal count identities](learning-geometry/radial-replication/piece-timing/README.md)

### Recent word fragments in ordinary pretraining

At 4,915,200 training targets, pooling recent alphabetic pieces improved next-token accuracy by 4.1–7.6 percentage points over raw inputs across dot and radial decoders on news, PubMed, XSum and arXiv. Both beat the earlier-piece control on loss across nine paired starts per decoder. These previously examined panels support a shared input improvement at this budget. [Per-source perplexity, accuracy and adjusted bounds](learning-geometry/radial-replication/pieces/README.md)

### How the training budget changes multi-letter lookup

Across 32 starts, doubling training to 2,048 updates raised strict success on ambiguous names from 83.07% to 94.00% for raw dot and from 76.58% to 98.12% for raw radial. Pooled readers reached 99.09% and 99.59%. Neither raw reader met the full catch-up test. [Trajectories, bit effects, KL proof and frozen score changes](learning-geometry/radial-replication/combine/learning/README.md)

### Combining letters on disjoint names

On 1,024 questions per start, paired training with a fixed five-letter summary reached 97.89% strict success for dot and 99.38% for radial. Without the summary, 5/32 dot and 8/32 radial starts fell below 50%. With it, neither did. The lower bound on the pooled radial lead was 0.86 points, short of the required one point. A fixed matcher was perfect. [Two experiments, per-start scores and Lean proof](learning-geometry/radial-replication/combine/README.md)

### Binding named settings after a swap

Across 44 documented functions in a controlled binary task, dot and radial both scored about 50% individually and solved 0/352 complete quartets in every fit. At the last checkpoint, even separate hindsight thresholds per name and quartet could rescue at most 6.29% for dot and 7.08% for radial. Exact name lookup solved every quartet. These prompts were constructed from function signatures. [Response geometry, controls and Lean proof](learning-geometry/radial-replication/doc-binding/README.md)

### Neural context on a shared development prior

| Perplexity | Frequency table | + Dot | + Radial | Pair counts | Pairs + dot | Pairs + radial |
|---|---:|---:|---:|---:|---:|---:|
| scikit-learn | 465.97 | 284.72 | 283.41 | 190.70 | 204.58 | 203.91 |
| Matplotlib | 409.15 | 282.58 | 281.59 | 165.87 | 199.44 | 199.48 |
| PyTorch docstrings | 332.35 | 174.59 | 172.37 | 163.92 | 153.61 | 152.36 |

Both attention rules improved on the development frequency table and a mismatched prefix on all three new panels. The extension to pair counts passed only on docstrings. [Fitted weights, controls and sensitivity to directory size](learning-geometry/radial-replication/context-prior/README.md)

### Automatic calibration on new Python sources

| Perplexity | Dot raw → fitted | Radial raw → fitted | Development unigram |
|---|---:|---:|---:|
| SciPy | 1327.92 → 572.27 | 1286.28 → 562.96 | 284.88 |
| SymPy | 1190.71 → 656.76 | 1153.15 → 644.53 | 369.77 |
| pandas docstrings | 367.20 → 280.94 | 374.95 → 274.64 | 267.12 |

Both networks improved in all nine starts on all three collections. The frequency table beat the fitted correction on each. Fitting beat a fixed frequency ratio only on SciPy. [Controls, bits per byte, uncertainty and Lean derivation](learning-geometry/radial-replication/tilt/README.md)

### Training exposure to double quotes

Replacing 5,835 single-quote tokens in news B training improved both attention rules on Python and NumPy. The joint test failed against a backtick control on NumPy. A fixed adjustment to two output logits achieved lower mean perplexity than the retrained models on both code panels. All panels had been opened.

| Radial PPL | Original | Quote training | Backtick training | Output adjustment |
|---|---:|---:|---:|---:|
| Python | 1114.69 | 986.22 | 1120.45 | 981.99 |
| NumPy | 1214.98 | 1097.56 | 1124.23 | 1079.86 |
| XSum | 190.59 | 181.99 | 190.91 | 184.30 |

[Both attention rules, all eight panels and the failed control](learning-geometry/radial-replication/quote/README.md)

### Training sample versus attention rule

Changing only the news half of training moved mean log loss more than changing attention on seven of eight opened panels. Both models preferred the same sample on each panel. No sample-by-architecture interaction passed. The standalone double quote accounted for about 158 of 197 millinats of radial’s Python sample gap in an exploratory decomposition.

| Perplexity | A dot | A radial | B dot | B radial |
|---|---:|---:|---:|---:|
| Python | 972.85 | 915.21 | 1133.42 | 1114.69 |
| NumPy | 1119.21 | 1041.97 | 1241.68 | 1214.98 |
| XSum | 214.30 | 209.57 | 191.63 | 190.59 |
| BillSum | 180.03 | 180.56 | 292.20 | 306.29 |
| arXiv | 203.52 | 201.98 | 187.97 | 186.89 |
| C4 | 309.09 | 305.11 | 273.24 | 270.99 |
| News | 155.05 | 150.47 | 96.21 | 95.75 |
| PubMed | 63.83 | 62.75 | 64.05 | 63.19 |

Medical training text is fixed. The news evaluation sample shares a shard with B. [Panel sizes, unigram baseline and paired tests](learning-geometry/radial-replication/source-cost/README.md)

### Which training sample changes the first layer?

On the same two code panels below, switching the news shard increased the loss saved by removing the first cost by **47.20 and 39.00 millinats per target** on the standard library and NumPy respectively. Both effects were positive in 9/9 fresh starts. The PubMed change was +5.06 and +7.88, positive in 5/9 and unresolved. This comparison measures sensitivity to a frozen intervention. [Four training combinations and six checkpoints](learning-geometry/radial-replication/crossed/README.md)

### Layer-specific key costs on code prefixes

| Source | Targets | Dot PPL | Radial PPL | First cost removed | Second removed | Both removed |
|---|---:|---:|---:|---:|---:|---:|
| Python standard library | 35,100 | 1108.14 | 1095.54 | 1082.69 | 1171.43 | 1166.01 |
| NumPy | 7,200 | 1263.60 | 1225.88 | 1214.49 | 1316.98 | 1316.87 |

On fresh NumPy prefixes, removing only the first cost passed against dot and improved whitespace continuation against radial. The overall gain against radial reversed in one training sample, failing the joint rule. These frozen edits measure next-token loss on selected prefixes. [Protocols, layer effects and paired uncertainty](learning-geometry/radial-replication/penalty/README.md)

### Where the BillSum gap came from

In the mixed training comparison below, 40,622 whitespace targets out of 228,300 contributed +45.59 millinats per target to radial’s +45.57 loss gap. Other tokens contributed −6.94 and +6.90 in the two training samples. Replacing a whitespace run with spaces widened the gap on identical following text by 13.35 millinats. Rotation reduced it by 0.15. Neither passed the fixed test on 1,346 previously evaluated bills. [Breakdown and controls](learning-geometry/radial-replication/layout/README.md)

### Fresh transfer and mixed-source training

| Panel | PubMed radial PPL before → after prefix correction | Mixed dot PPL | Mixed radial PPL |
|---|---:|---:|---:|
| XSum | 2,618.01 → 882.51 | 202.95 | 200.35 |
| BillSum | 62,977.86 → 445.54 | 231.77 | 242.58 |
| arXiv | 182.39 → 183.12 | 195.06 | 193.04 |
| C4 | 3,171.26 → 935.32 | 290.57 | 288.09 |

The prefix correction passed on XSum, BillSum and C4 for both PubMed-trained architectures. Mixed training columns are uncorrected. Radial beat dot on XSum, arXiv and C4, while BillSum favored dot. Only mixed dot on BillSum cleared both single sources. Each fit saw 4,915,200 training targets. Evaluation used 2,048 documents per panel except 1,522 eligible BillSum openings. [Paired decisions and denominators](learning-geometry/radial-replication/online/README.md) · [Interactive comparison](https://www.raulv.dev/KAM/results.html#training-mix)

### Why did the PubMed models fail on C4?

On the opened C4 panel, 11.03% of targets contained an ASCII capital. The sampled PubMed training targets contained none. A sequential mixture of the original group prediction and visible prefix counts reduced C4 perplexity from 3,144.85 to 937.41 for dot and 3,149.46 to 935.25 for radial. On arXiv the same radial correction cost 0.74 perplexity. The guarantee is at most one extra bit per article over the better of two predefined predictors. Both architectures benefit. [Analysis and Lean proof](learning-geometry/radial-replication/case/README.md) · [Course](https://www.raulv.dev/KAM/results.html#case-transfer)

### Does radial attention transfer to new text sources?

| Training → evaluation | Dot PPL | Radial PPL | Scaled dot | Scaled radial | Scaled cosine | Fixed radial decision |
|---|---:|---:|---:|---:|---:|---|
| News → arXiv | 550.85 | 547.24 | 551.17 | 547.00 | 549.86 | Unresolved |
| News → C4 | 240.61 | 238.08 | 240.62 | 238.10 | 239.32 | Passed |
| PubMed → arXiv | 185.75 | 182.77 | 185.76 | 182.75 | 183.38 | Passed |
| PubMed → C4 | 3,144.85 | 3,149.46 | 3,145.36 | 3,150.69 | 3,130.31 | Failed to improve |

Two orders and nine paired starts per source. Each fresh custom panel has 307,200 targets. No comparison passed all four paths. Every PubMed-trained model scored worse than uniform on C4 (PPL 2,046). A PubMed unigram baseline scored 3,824.15. [Uncertainty, bits per byte and frequency checks](learning-geometry/radial-replication/domain/README.md) · [Course](https://www.raulv.dev/KAM/results.html#domain-transfer)

### Can a larger prediction change help the observed token?

After equal recovery on the opened PubMed panel, the early-minus-late loss gap of +1.525 millinats per target comprised +2.729 of KL divergence and −1.204 from the observed token term. News had no stable difference across starts. The local Fisher quadratic estimated KL with mean absolute error between 1.60% and 7.52% of mean KL across eight comparisons. This measures distribution change between trained models. [Analysis and proof](learning-geometry/radial-replication/prediction/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#prediction-gap)

### Does the early disadvantage survive a shared learning rate?

With equal 128-step recovery and two counterbalanced orders, early minus late excess loss was −0.08 millinats per news token and +1.53 on PubMed. The directional comparison passed only on PubMed. Both disruptions still hurt both sources. These opened panels do not establish a universal sensitive period. [Results and optimizer motion](learning-geometry/radial-replication/clock/README.md) · [Course](https://www.raulv.dev/KAM/results.html#gradient-clock)

### Does normal training repair an early gradient disruption?

On the same opened panels, 128 updates with swapped signs followed by 896 normal updates left 4.06 and 6.28 millinats per target of excess loss on news and PubMed. Swapping only the last 128 cost 0.04 and 0.07. Cumulative scheduled learning rate was 59.36 times larger early. This supports persistence under this schedule and leaves intrinsic sensitivity to training age unresolved. [Timing and recovery](learning-geometry/radial-replication/timing/README.md)

### Does a sign swap hurt more than a size swap?

On the same opened news and PubMed panels, swapping the first-layer radial gradient sign across articles cost 3.27 and 5.55 millinats per token more than swapping size, respectively. All 18 paired starts agreed. The excess over a control turning through the sign swap angle was −0.09 and +0.03. The test for sign-specific damage beyond angular disruption failed. [Factorial results and geometry](learning-geometry/radial-replication/factor/README.md) · [Course](https://www.raulv.dev/KAM/results.html#gradient-angle)

### Does the radial gradient need to reach the right key?

| Fresh panel | Dot PPL | Full radial | Matched rotation within article | Same position across articles |
|---|---:|---:|---:|---:|
| CNN/DailyMail | 86.86 | **85.85** | 86.80 | 87.01 |
| PubMed | 52.15 | **50.92** | 51.88 | 51.92 |

Nine new starts, one new training order and 307,200 fresh evaluation targets per source. Both matched first-layer rotations and dot lost to full radial in every start. First-only beat second-only in 7/9 news starts, below the required eight. Neither source established that dropping the second gradient costs less than five millinats per token. [Results, protocol and proof](learning-geometry/radial-replication/recipient/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#gradient-recipient)

### Does the radial gain persist with twice the width and training data?

| Source | Dot perplexity | Radial | Detached cost | Sharpened dot |
|---|---:|---:|---:|---:|
| CNN/DailyMail | 91.54 | **90.11** | 91.33 | 91.85 |
| PubMed | 52.18 | **51.04** | 52.89 | 51.88 |

At 1.71M parameters and 4,915,200 training targets, radial beat dot and the detached-gradient control in 9/9 starts per source. Each fresh custom holdout has 614,400 targets. Gains over dot were 1.55% and 2.20%. Two widths do not establish a scaling law. [Checks, uncertainty and compute](learning-geometry/radial-replication/scale/README.md) · [Course](https://www.raulv.dev/KAM/results.html#radial-gradient)

On the same panels, restoring the first layer gradient alone beat restoring the second alone in 7/9 news and 9/9 PubMed starts. The predicted layer-two advantage failed.

### Does a fixed distance score improve ordinary next-token prediction?

| Held-out prefixes | Dot perplexity | Fixed radial perplexity | Paired starts favoring radial |
|---|---:|---:|---:|
| CNN/DailyMail | 175.34 | **173.66** | 8/9 |
| PubMed | 74.45 | **73.96** | 9/9 |

Each two-layer model trained on 2,457,600 targets. Each custom holdout has 614,400 targets across 4,096 articles. Both tests passed the locked replication criteria. The signed gate lost the earlier pilot. Transfer from PubMed to news was inconsistent. [Loss, uncertainty and controls](learning-geometry/radial-replication/README.md) · [Interactive geometry](https://www.raulv.dev/KAM/results.html#key-cost)

### Can previous text forecast the cost of a parameter change?

On 16,384 fresh CNN/DailyMail articles, prior-batch KL ranked reflected next-batch loss changes at equal distances correctly **94.62% for dot and 91.32% for radial**. Forward-only ordering fell to **49.74% and 55.99%**. Each accuracy uses 1,152 dependent comparisons across nine starts. Choosing lower KL lost to always choosing the confidence displacement. This diagnostic does not establish better pretraining. [Results and proofs](learning-geometry/competing-tokens/forecast/README.md) · [Course](https://www.raulv.dev/KAM/results.html#forecast)

### How much does the location of a prediction change matter?

At equal per-token KL, exchanging competing-token probabilities hurt the next AdamW step more than exchanging confidence in **4/4 PubMed tests and 2/4 news tests** under the prespecified sign and uncertainty rule. Dot passed both budgets on both sources. One radial start reversed at both news budgets. Full-budget news effects averaged +0.0328 and +0.0284 millinats per token for dot and radial. These are one-step sensitivities. No architecture or optimizer improvement was established. [Measurements, formal result and controls](learning-geometry/competing-tokens/positions.md) · [Course](https://www.raulv.dev/KAM/results.html#positions)

### Does target confidence explain the change in update preference?

[Protocol and derivation](learning-geometry/competing-tokens/README.md) · [Interactive example](https://www.raulv.dev/KAM/results.html#competing-tokens)

**Equal-KL control.** The original preference contrast shrank from 0.639–0.936 to −0.012–0.040 millinats per token after matching the size of the probability changes. None of the four matched contrasts passed. The decomposition below describes full exchanges only. [Matched results and proof](learning-geometry/competing-tokens/matched.md).

We exchanged target confidence and the distribution over alternatives between two training paths. Preference is next-batch loss after AdamW minus loss after a scaled current-gradient step. Contributions sum to native preference minus preference with the other path’s errors, in millinats per token. The difference is alternatives minus confidence. Each study used nine paired starts per architecture and 48 probe times. PubMed used a separate training shard and new starts. This is a mechanism diagnostic.

| Training stream | Attention | Confidence | Alternatives | Alternative share | Worst difference across starts | Adjusted lower limit |
|---|---|---:|---:|---:|---:|---:|
| FineWeb | Dot | 0.333 | 1.024 | 75.5% | 0.618 | 0.284 |
| FineWeb | Radial | 0.326 | 0.964 | 74.8% | 0.516 | 0.271 |
| PubMed | Dot | 0.072 | 1.008 | 93.3% | 0.832 | 0.457 |
| PubMed | Radial | 0.071 | 0.939 | 92.9% | 0.760 | 0.415 |

### Does replacing AdamW’s direction help throughout training?

[Training study](learning-geometry/step-transfer/README.md) · [Figure and explanation](https://www.raulv.dev/KAM/results.html#step-transfer)

The tensor-matched current gradient won 735 of 864 one-step probes on the next FineWeb batch. Repeating it after step 128 lost all 36 paired final domain comparisons. Keep AdamW. Opened panels, nine starts per architecture, 2,304 scoring windows per source, two encodings. Each cell gives mean token NLL and perplexity in parentheses. Length sums the non-decay step norms during the 384-step continuation. Local tensor is the primary replacement. Replay tensor copies the ordinary length schedule.

| Model | Direction | FineWeb | C4 | arXiv | PubMed | Length |
|---|---|---:|---:|---:|---:|---:|
| Dot | AdamW | 3.38411 (29.49) | 3.41735 (30.49) | 3.81261 (45.27) | 3.75143 (42.58) | 65.97 |
| Dot | Local tensor | 3.54565 (34.66) | 3.56926 (35.49) | 3.92854 (50.83) | 3.87901 (48.38) | 77.81 |
| Dot | Local global | 3.54754 (34.73) | 3.56970 (35.51) | 3.92086 (50.44) | 3.87509 (48.19) | 81.19 |
| Dot | Replay tensor | 3.56527 (35.35) | 3.58712 (36.13) | 3.94139 (51.49) | 3.89497 (49.15) | 65.97 |
| Radial | AdamW | 3.37723 (29.29) | 3.41062 (30.28) | 3.80957 (45.13) | 3.74900 (42.48) | 65.73 |
| Radial | Local tensor | 3.53512 (34.30) | 3.55880 (35.12) | 3.92384 (50.59) | 3.87430 (48.15) | 77.52 |
| Radial | Local global | 3.53659 (34.35) | 3.55891 (35.12) | 3.91607 (50.20) | 3.86976 (47.93) | 80.96 |
| Radial | Replay tensor | 3.55400 (34.95) | 3.57594 (35.73) | 3.93583 (51.20) | 3.88936 (48.88) | 65.73 |

### What can an output head learn with the decoder frozen?

[Training and proof](learning-geometry/hierarchical-head/README.md) · [Learning curves](https://www.raulv.dev/KAM/results.html#hierarchical-head)

With the decoder frozen after 128 steps, the grouped head with byte-frequency training passed 32/32 Web checks and 20/32 science checks. It saved 20.95 and 29.27 millinats per native token against freezing alone. The equally sized token head with the same objective essentially tied it on compact science. Continuing full training scored better. Development panels only, 2,304 scoring windows per source.

### Does retraining beat a direct probability correction?

[Scores and uncertainty](learning-geometry/output-correction/README.md) · [Interactive demonstration](https://www.raulv.dev/KAM/results.html#byte-odds)

On 2,304 opened windows per source, the frozen exposure correction beat retraining by 13.93 millinats per token on arXiv and 9.55 on PubMed. Ordinary training led on Web. Reweighting all sources to shared adjacent-token frequencies reversed the science result. Retraining passed all 24 matched checks and 48 of 72 overall. The shared distribution retains about half the mass. Neither architecture established a consistent training advantage.

### Do text conventions change the apparent domain advantage?

[Paired spacing edits](learning-geometry/text-conventions/spacing/README.md) · [Frequency matching](learning-geometry/text-conventions/conventions/README.md) · [Course graphic](https://www.raulv.dev/KAM/results.html#spacing)

On 2,304 previously examined windows per source, the calibrated advantage of first-byte frequency training over ordinary training differed by 29.62 millibits per suffix byte between science and Web. Removing eligible spaces before commas and periods reduced that difference to 15.03, a 49.3% reduction. Neither architecture cleared the test for more than half. Both models scored worse on spaced text. The auxiliary model lost less. Editing only the history had little effect. This finding concerns formatting sensitivity in small dot and radial models.


### What happens when we shuffle training labels?

[Both experiments and controls](learning-geometry/byte-regularization/README.md) · [Course graphic](https://www.raulv.dev/KAM/results.html#byte-regularization)

On 2,304 previously examined windows per source after separate calibration, rolled byte labels saved 0.0203 nats per token on scientific text and cost 0.0055 on Web. A fixed training histogram at intact token boundaries saved 0.0343 on science and cost 0.0025 on Web. Dot and radial both showed the tradeoff. The proposed cut-prefix correction failed the Web safety and intact-context comparisons.


### Does averaging two encodings help predict the next byte?

[Locations, controls and accuracy](learning-geometry/byte-cuts/README.md) · [Course graphic](https://www.raulv.dev/KAM/results.html#byte-cuts)

On 3,072 previously examined windows per source, one newly sampled byte cutoff per window, the arithmetic probability average beat each single encoding in all nine starts. C4 / arXiv / PubMed next-byte loss in nats was 2.7661 / 3.0047 / 2.8553 for dot and 2.7626 / 3.0049 / 2.8560 for radial. At the original token-defined boundary the separate-space forecast won instead. Two forward passes, no consistent architecture winner.

### Does faster fitting recover the right geometry?

[Two-ring study](learning-geometry/rings/README.md) · [Interactive training paths](https://www.raulv.dev/KAM/results.html#rings)

On 128 paired synthetic runs, Fisher fit the noisy training labels faster but lost to fixed whitening at step 32. Expected log loss on reversed angular clusters was .4774 versus .4097 nats. Comparing at equal training loss narrowed the difference to .0209. The advantage required for Fisher failed. No natural-text claim.

### Can perfect rankings lose on log loss?

[Three-input proof and fitting study](learning-geometry/ranking-loss/README.md) · [Change the confidence](https://www.raulv.dev/KAM/results.html#ranking-loss)

The bounded product fit all three rankings in 48/64 random-batch runs versus 0/64 for temperature, yet averaged 0.64188 versus 0.59328 nats. The product has a sharp loss lower bound of 0.63260. A temperature setting reaches 0.57809 while missing one input. The product failed the loss criterion. Synthetic fitting diagnostic only.

### Does a learned key penalty help pretraining?

[Perplexities, methods and trajectory plot](learning-geometry/key-penalty/README.md) · [Worked derivation](learning-geometry/key-penalty/DERIVATION.md) · [Lean](learning-geometry/key-penalty/Gauge.lean)

In nine paired starts, fixed radial attention averaged 26.655 / 40.443 / 37.409 token perplexity on C4 / arXiv / PubMed. Learning a penalty from ½ gave 26.733 / 40.551 / 37.567. Dot gave 26.884 / 40.491 / 37.579. The learned penalty failed. Changing parameterization while matching initial predictions contributed more on average than changing the initial function in a separate fixed ½ versus 1 comparison. The ordering varied by seed. Previously examined sources, 512 steps and a 636k-parameter decoder.

[AdamW recovery control](learning-geometry/key-penalty/TRANSPORT.md) · When the initial function stayed fixed at the midpoint, compensating for the rescaling reduced the mean absolute gap from 1.485 / 3.446 / 2.510 to below 0.00001 millibits per byte on all three sources. All nine paired gaps shrank per source. This is an optimizer equivalence test.

### Does query sensitivity survive matching output KL?

[Decision and uncertainty](learning-geometry/matched-distance/README.md) · [Interactive probability triangle](https://www.raulv.dev/KAM/results.html#distance-lab)

The radial-minus-dot excess loss from exchanging an encoding coordinate relative to four controls averaged +0.407 / +0.545 / +0.562 millinats per retained token on C4 / arXiv / PubMed. The planned comparison failed. Minimum matched coverage was 72.0% / 74.9% / 77.2% against a 90% requirement. One initialization reversed the contrast on arXiv and PubMed. Opened panels and nine fits per model. No prediction gain follows from sensitivity.

[Strict history replay](learning-geometry/matched-distance/STARTS.md) confirmed that all 16 positions admitted by a target-index error had already dropped out of the matched and derivative scores. Across nine additional initializations, the radial-minus-dot slope was positive in 8/9, 7/9 and 7/9 starts with the original controls. Balancing both signs of each control gave 8/9 on each source. This exploratory change leaves the failed decision in place.

### Can a probe predict which signals attention uses?

[Paired intervention and Lean derivation](learning-geometry/policy-exchange/README.md) · [Visual comparison](https://www.raulv.dev/KAM/results.html#policy-exchange)

On 191,077 matched next-token positions from C4, arXiv and PubMed, the encoding probe was more accurate on dot (69.6–71.3%) than radial (60.3–61.2%). Swapping one coordinate of the second-block query input raised radial loss by 4.25–4.83 millinats per target. The broader screen included 235,692 positions, of which 16 first differed at the target itself. A fixed single-input correction passed only two of six radial comparisons and no dot comparisons on full suffixes. Previously examined data. No model promotion.

### Does space attachment matter at identical token counts?

[Matched space experiment](learning-geometry/space-attachment/README.md) · [Four-source plot](https://www.raulv.dev/KAM/results.html#space-attachment)

Reattaching spaces at fixed vocabulary and length reduced the training × inference interaction from 167.40 to 42.83 millibits per target byte. It raised prediction costs by 114.06 for dot and 118.31 for radial on previously examined data. The extra radial cost reversed in two of 12 paired comparisons. A bigram model also lost, leaving local predictability as a potential explanation.

### Which block learns to depend on radial attention?

[Switching one block at a time](learning-geometry/block-reliance/README.md) · [Learning curves](https://www.raulv.dev/KAM/results.html#block-reliance)

Across previously examined FineWeb-Edu, C4, arXiv and PubMed panels, restricting whitespace merges at fixed vocabulary increased the training × runtime interaction by 163.36 millibits per target byte. The first block contributed 154.25. The radial prediction advantage rose by 6.42 on average but reversed direction in two of 12 paired contrasts. The stricter prediction criterion failed. Training used identical bytes and updates with 71% more token targets under restricted merges.

### Can a single mixing weight improve copy predictions across sources?

[FineWeb and C4 comparison with Lean bound](learning-geometry/blend-bound/README.md) · [Curves](https://www.raulv.dev/KAM/results.html#blend-bound)

Previously examined panels with 768 documents each. The learned blend cost 0.124–0.270 millibits per overall byte against a direct confidence-aware gate fitted on the entire source. Even using the scoring outcomes to pick a separate fixed weight per seed and refitting both forecasts on the full source left 18 of 24 neural comparisons below zero savings. The remaining six could save less than 0.016 each. No promotion.

### When should the decoder trust a unanimous vote?

[Proof, score breakdown and paired intervals](learning-geometry/copy-optimum/README.md) · [Visual guide](https://www.raulv.dev/KAM/results.html#copy-optimum)

Exploratory Brown follow-up on 257,073 target bytes. Compared with a direct gate without confidence inputs, estimated reliability reduced binary squared error across all six comparisons. Log savings in millibits per overall byte were −0.260 / −0.203 for original dot / radial and −0.293 / −0.291 for free merges. Both original neural intervals include zero. Witten–Bell gained +0.698 / +0.358 on original / free merges. The neural rule failed the two-control test. Retain the simpler direct gate.

### Does learned copying transfer to Brown?

[Transfer study](learning-geometry/brown-copy/README.md) · [Course figure](https://www.raulv.dev/KAM/results.html#brown-copy)

| Brown bits per byte | Raw | Joint copy | Explicit features | Features plus state | Counts with explicit features |
|---|---:|---:|---:|---:|---:|
| Original dot | 2.8115 | 2.7609 | 2.7682 | 2.7654 | 2.3156 |
| Original radial | 2.7943 | 2.7460 | 2.7517 | 2.7490 | 2.3156 |
| Free merges dot | 2.7584 | 2.7137 | 2.7146 | 2.7140 | 2.3882 |
| Free merges radial | 2.7583 | 2.7138 | 2.7146 | 2.7140 | 2.3882 |

500 files, 257,073 target bytes. Three paired fits. The joint pointer passed all four transfer comparisons. The extra benefit of hidden state over explicit features fell below the required one millibit per byte with free merges. Counts led. The explicit and combined gates used extra Web calibration data.

### Can a decoder learn when to copy?

[Study and proofs](learning-geometry/byte-pointer/README.md) · [Learning curves](https://www.raulv.dev/KAM/results.html#byte-pointer)

| JOSS bits per byte | Raw | Fixed copy | Learned copy | Shifted control | Counts |
|---|---:|---:|---:|---:|---:|
| Original dot | 2.6541 | 2.5968 | 2.5832 | 2.6545 | 2.1771 |
| Original radial | 2.6402 | 2.5828 | 2.5699 | 2.6401 | 2.1771 |
| Free merges dot | 2.5959 | 2.5468 | 2.5319 | 2.5975 | 2.2904 |
| Free merges radial | 2.5959 | 2.5471 | 2.5319 | 2.5975 | 2.2904 |

On 355,018 bytes from 227 previously examined papers, a 97-parameter gate beat all three neural controls across both encodings and attention rules. It also beat a single weight optimized in hindsight. Counts still led. Gains were concentrated at repeated prefixes.

### Does radial scoring help on identical next-byte predictions?

[Study, proof and score files](learning-geometry/byte-readers/README.md) · [Course figure](https://www.raulv.dev/KAM/results.html#byte-readers)

| Encoding | Dot bits/byte | Radial bits/byte | Dot bits per repeat | Radial bits per repeat | Counts bits per repeat |
|---|---:|---:|---:|---:|---:|
| Original | 2.7481 | 2.7316 | 3.6054 | 3.5883 | 3.3524 |
| Forced breaks | 2.7723 | 2.7657 | 3.7561 | 3.7475 | 3.6365 |
| Free merges | 2.7115 | 2.7113 | 4.3305 | 4.3315 | 4.1745 |

Four opened collections, 1,637,450 target bytes and 2,002 prefixes ending with a repeated four-byte string. Each collection receives equal weight. Three paired fits per encoding. Removing the original radial model’s key penalty cost 0.12957 bits/byte, while its trained advantage over dot was 0.01656. **Transfer criterion failed.** One forced-break seed lost on repeats, and free merges missed both minimum improvements. Counts led the repeat probe throughout.

### How much does the right match help on new websites?

The [fresh FineWeb-Edu replication](learning-geometry/freshhosts/README.md) covered 384 new host families and 98,304 predictions. Frozen two-token counts reached perplexity 21.546, the one-token lookup 19.361, the half-turn control 19.574 and the composite **19.073**. The composite saved 15.01 [12.08, 18.20] millinats per target over one-token lookup, with simultaneous intervals from 48,000 paired host resamples. These hosts came from a familiar collection and are separate from the earlier 384-host panel.

**The comparison matters.** The gain was 25.96 over the fixed half-turn. In a [post hoc analysis of every rotation](learning-geometry/randomization/README.md), the expected gap was 23.78. Randomizing the vote itself cost 8.76 millinats, leaving 15.01 attributable to using the longer match over the same simple vote. This is evidence for a fixed lookup mechanism. The experiment trained no neural query.

### Did the lookup survive a change of genre?

**Yes, in one new historical collection.** We froze the two-token count predictor and reader settings before scoring the earliest eligible annual messages to Congress for 28 US presidents. After text and token overlap screening, 635 windows yielded 40,640 actual next-token predictions.

| Fixed system | Perplexity ↓ | Composite gain, millinats per token |
|---|---:|---:|
| Bare counts | 17.101 | +19.55 [8.46, 31.04] |
| One-token lookup | 16.881 | +6.56 [3.35, 10.12] |
| Rotated long match | 17.004 | +13.82 [9.82, 18.31] |
| Composite lookup | **16.770** | Reference |

All three adjusted lower bounds exceeded the prespecified +1 threshold. The paired bootstrap resampled 27 surname groups, with possible shared style and authorship. Removing any five neighboring groups left all three point estimates positive. This is a transfer result for a fixed retrieval rule. It does not compare neural attention variants. [Source screening and uncertainty](learning-geometry/historical/README.md)

### Where did the next-token gain come from?

[Training curves and controls](learning-geometry/responsibility/README.md) · [Four edits](learning-geometry/binding/README.md) · [Storage comparison](learning-geometry/packed/README.md) · [Interactive derivation](https://www.raulv.dev/KAM/reader-training.html)

One shared pass over 2,097,152 labels. The 631,038-parameter decoder saw at most 128 tokens. Each opened panel scores the last 64 labels per window. Lower perplexity is better. JOSS here has a different context and denominator from the earlier publisher transfer.

| Training and readout | Web · 98,304 tokens · 384 hosts | JOSS · 164,288 tokens · 227 papers |
|---|---:|---:|
| Ordinary dot, bare | 43.420 | 53.531 |
| Ordinary dot, add fixed composite lookup | 35.962 | 42.199 |
| Train dot with one-token lookup, test with composite | 35.737 | 41.865 |
| Train and test dot with composite | 35.736 | 41.863 |
| Train and test norm-restored SiLU with composite | 35.854 | 42.045 |
| Smoothed counts with five preceding tokens, fixed depth | 26.486 | 35.697 |
| Exact packed counts with two preceding tokens, depth informed by prior sweep | 20.404 | 26.075 |
| Same counts plus a one-token lookup | 18.412 | 22.202 |
| Same counts plus a rotated long vote | 18.607 | 22.448 |
| Same counts plus the fixed composite lookup | **18.132** | **21.858** |

**Training through memory helped on misses.** On Web, adding the lookup to ordinary dot saved 188.457 millinats per target. Holding that lookup fixed, training with it saved a further 6.316 [4.243, 8.937]. Misses contributed +8.575 and hits −2.259. The last comparison against one-token training was just +0.034 [−0.077, 0.124]. No training variant or incremental SiLU effect passed every registered gate. Intervals use 24,000 crossed whole-host and seed resamples with 18-comparison adjustment. Eight paired seeds plus a technical repeat.

**The external rule passed without learning.** Every tested bare decoder solved zero complete four-edit sets. Jointly trained dot with the lookup passed 88.83% on 811 Web prefixes and 92.11% on 1,626 JOSS prefixes across seeds. With the same lookup the untrained model passed 100%. For nonspace anchors the trained figures were 41.15% and 47.87%. These constructed rankings test a specified rule. On the original text, moving the long-match vote to the foil worsened loss by 148.22 and 154.60 millinats per selected token, descriptively. [Actual labels, denominators and limitations](learning-geometry/binding/README.md)

**Adding labels did not teach the rule.** In a [separate two-seed pilot](learning-geometry/supervision/REPORT.md), both query forms solved zero complete sets even among the 8,192 training quartets per seed. The balanced objective reduced the pair loss by shrinking token preferences. Web next-token loss increased by 0.5427 [0.5346, 0.5508] nats for dot and 0.5463 [0.5382, 0.5543] for SiLU. A nearby sham cost about as much. Intervals resample hosts conditional on the two fits. Both decoders solved a separate fixed-position, fixed-symbol control in the initial seed. A [second control seed](learning-geometry/factors/REPORT.md) failed at 64 updates and passed at 256. The registered control gate failed.

**Can we fix the decision threshold?** A [post hoc oracle](learning-geometry/preference/README.md) allowed a separate, optimal bias on each quartet. It could recover only 1 of 1,622 Web seed–quartet pairs for supervised dot and 0 of 1,622 for SiLU. Neither had any success with a strict margin above 0.00001. The ordering of the scores restricts what a common shift can accomplish.

**A narrower positive result.** In a [six-seed synthetic test](learning-geometry/exposure/REPORT.md), all positions were fixed and all symbols appeared in training. With 32 active cue and value symbols, increasing exposure per tuple from two to 16 passes raised complete rankings from 77.73% to 94.86% for dot and 91.86% to 99.77% for SiLU. Batch sizes and compute changed with exposure. The query comparison is descriptive. This is a learning result on familiar symbols in held-out filler contexts reused from an earlier pilot, with no natural-text transfer claim.

**A strong simple control.** Exact two-token counts needed 2,214,231 of the 2,524,152 bytes allowed for FP32 weights. Their advantage over joint dot was 0.5604 [0.5303, 0.5897] and 0.4734 [0.4450, 0.5016] nats per token, adjusted across four comparisons. The prior sweep informed the history depth. Reconstructed count arrays took 8,673,136 bytes. These results concern persistent storage on opened data.

**The lookup still helps the stronger predictor.** With the packed counts frozen, the [same composite vote](learning-geometry/countread/README.md) saved 118.1 [100.3, 137.4] millinats per Web token and 176.4 [158.0, 196.1] on JOSS. It beat the one-token vote by 15.3 [12.4, 18.5] and 15.6 [13.3, 18.0]. It also beat a rotated long vote. These comparisons use 48,000 paired group resamples, with no artificial seed replication. The benefit survives a stronger base model on these panels. No learned query was needed.

### What did the revision reader remember?

On 1,810 ordinary pairs across 28 quarters, the direct GRU beat the signed gate by 0.03810 [0.00597, 0.07491] nats per pair. Both lost to a 50/50 forecast. On 684 shocks outside three influential dates, the direction of historical revised errors helped by 0.00948 [0.00085, 0.01866]. On the 590 unmatched shocks the estimate was 0.00766 [−0.00035, 0.01678]. Timely trust and broad transfer remain unresolved. These exploratory comparisons reuse an opened panel. Individual publication times are unverified. [Seven diagnostics and 39 checked estimates](learning-geometry/revisionhistory/README.md)

### What transferred to new data?

**Two different ways to use an earlier passage improved prediction.** Each comparison used three frozen step-8,832 decoders and kept its earlier settings. One changed which continuations the reader returned. The other changed how much the decoder trusted memory. Each used a different evaluation sample.

| Test | Targets | Comparison | Result |
|---|---:|---|---|
| [JOSS · 227 papers](learning-geometry/publisher/README.md) | 306,649 | One-token copy → fixed blend → adaptive blend | Token perplexity 36.795 → 35.761 → **35.652** |
| [FineWeb-Edu · 320 new .com families](learning-geometry/host/README.md) | 76,309 | Copy → learned weight | NLL 3.4382 → **3.4047** |
| FineWeb-Edu · 320 new .org families | 76,584 | Copy → learned weight | NLL 3.4726 → **3.4405** |
| FineWeb-Edu · 320 other new families | 76,406 | Copy → learned weight | NLL 3.4751 → **3.4434** |

**New publisher.** A fixed blend of short and long matches captured 90% of the log loss saved over one-token copy. Adapting the mix saved another 3.05 [2.68, 3.42] millinats per target. The full improvement over copy was 31.54 [28.31, 35.11]. All nine planned comparisons passed with paired whole-date resampling and a 95% family target. The [first metadata check failed](learning-geometry/publisher/SOURCES.md). Before scoring, we verified publication dates against the journal deposits on the same roster. The source contains technical prose and recurring package names. This is a prospective transfer test under the amended date check.

**New websites.** The [frozen copy weight rule](learning-geometry/host/README.md) reduced mean loss on 920 of 960 previously unseen website families. On the three panels its penalty when the token was absent fell by 31.2%, 33.8% and 32.4%. The collection was familiar. [Combining both decisions](learning-geometry/composition/README.md) saved 54.37, 60.91 and 67.79 millinats over copy on previously opened Web, APNIC and DataCite panels. Those are separate diagnostic results.

### Did the nonlinear query improve pretraining?

**No advantage in these matched runs.** Four paired seeds each saw 16,777,216 target bytes in 4,096 updates. All weights learned jointly. Compare rows within each matched design. These small from-scratch byte models used previously opened evaluations, and a prior order-five count model scored 1.9595 bits/byte on the WikiText tape.

| Matched design | WikiText · 61 articles, bits/byte | WikiText byte PPL | CRS · 128 reports, bits/byte | CRS byte PPL |
|---|---:|---:|---:|---:|
| [39,756 weights](learning-geometry/embedding/README.md) · dot | 2.8323 | 7.12 | 3.9007 | 14.94 |
| Nonlinear | 2.8675 | 7.30 | 3.9202 | 15.14 |
| Whitened dot | 2.8632 | 7.28 | 3.9415 | 15.36 |
| Whitened nonlinear | 2.9023 | 7.48 | 4.0027 | 16.03 |
| [29,132 weights](learning-geometry/tied/README.md) · shared code, dot | 2.8597 | 7.26 | 3.9752 | 15.73 |
| Shared code, nonlinear | 2.8784 | 7.35 | 4.0525 | 16.59 |
| Separate codes, dot | 2.9345 | 7.64 | 4.1614 | 17.89 |
| Separate codes, nonlinear | 2.9677 | 7.82 | 4.1832 | 18.17 |

The whitened nonlinear query cost 0.03906 [0.02820, 0.05133] extra bits per byte on WikiText relative to whitened dot. The effect of whitening on that gap remained uncertain. At the second budget, a shared 18-dimensional byte code beat two separate 10-dimensional codes. The [matched-width follow-up](learning-geometry/width/README.md) traced the WikiText advantage to extra dimensions. Averaging the two paths, widening saved 0.08683 bits/byte for dot and 0.10369 for KAM. Sharing at fixed width had no reliable benefit. The follow-up changes parameter count to isolate each design choice. Neither experiment established a preferential benefit for KAM. Token perplexities from the memory readers use a different prediction unit.

**Replay limit.** A subsequent diagnostic attempted to reproduce the ordinary dot arm before editing any queries. Two replays missed the maximum per-report tolerance of 0.000001 bits/byte on CRS at step 4,096, with discrepancies of 0.00000195 and 0.00000675. Both stopped there. No query intervention was scored. The tables give the original estimates.

### Did the model learn useful structure?

* [Neighborhoods](learning-geometry/topology/RESULT.md) · On 68,510 APNIC targets, nine standalone dot-copy fits scored 5.015–5.024 nats versus 5.261 with uniform attention. On 581 anchors, none of the nine neighborhood gains cleared the matched permutation threshold. [Change the coordinates without changing the forecast](https://www.raulv.dev/KAM/query-neighbors.html).
* [Revision histories](learning-geometry/revision/RESULT.md) · Training the recurrent encoder widened the ordinary direct reader advantage by 0.03907 [0.01373, 0.07345] nats for variable versus constant histories. Both ordinary losses exceeded a fair coin. On 449 eligible shocks over 21 quarters, [recent individual errors](learning-geometry/timing/RESULT.md) saved 0.00841 [−0.00215, 0.01917] nats over sharing the pair mean. Timely trust remains unproven.
* [Unlabeled axes](learning-geometry/axes/REPORT.md) · In a separate controlled experiment with equal covariance, a fourth-moment correction saved 45.47 millinats under fourfold stretch at strong signal and cost 123.57 at weak signal. A proved ambiguity limits what unlabeled inputs can reveal.

### When does a better memory improve the next word?

[Interactive query geometry](https://www.raulv.dev/KAM/query-scale.html) · [Detailed reports and controls](learning-geometry/README.md)

**Predicting with memory.** Lower token perplexity is better. These are three fixed small decoders at step 8,832. Fit and calibration used 128 and 64 separate Web hosts. All three evaluation panels had been examined before. The short key retrieves continuations of the previous token. The long key uses the longest exact match. All rows after the frozen decoder keep the same total memory weight.

| Reader | Web · 64 hosts | APNIC · 44 dates | DataCite · 31 dates |
|---|---:|---:|---:|
| Target tokens | 53,999 | 68,510 | 36,896 |
| Frozen decoder | 35.576 | 40.067 | 48.125 |
| One-token copy | 29.953 | 31.812 | 31.917 |
| Long key at copy weight | 30.150 | 32.059 | 32.532 |
| Constant blend | 29.303 | 31.186 | 31.239 |
| Adaptive blend | **29.262** | **31.079** | **31.127** |

The [adaptive blend](learning-geometry/backoff/README.md) saved 23.35 [18.40, 28.50], 23.32 [18.64, 28.57] and 25.05 [18.16, 32.73] millinats per target over copy in column order. The gains over a constant blend were smaller at 1.41, 3.44 and 3.58. When the correct token was absent the penalty stayed fixed. In a [separate experiment](learning-geometry/mass/README.md), learning **how much** to copy with a one-token key saved 31.9, 38.0 and 42.7 millinats over copy, reducing nonrepeat damage by 34.3%, 25.3% and 16.4%. The effects cannot be added from these comparisons.

**Teaching the decoder.** After 32 Web updates, [teaching membership](learning-geometry/layers/README.md) lowered the loss on the correct group by 3.403 millinats per target and raised the loss on the word within that group by 4.506. The total rose by 1.102 before rounding. Four directions reproduced 93.7% of the conditional cost with a fixed output head. [Subtracting a fitted shift](learning-geometry/drift/README.md) also removed most of the group benefit.

| Post hoc test at update 32 · excess NLL in millinats per target | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Sharpened self vs raw self | −1.405 | −0.900 | +0.178 |
| Corrected and sharpened student vs raw self | −1.108 | −0.571 | +0.394 |
| Corrected and sharpened student vs sharpened self | +0.297 [0.253, 0.341] | +0.329 [0.300, 0.358] | +0.216 [0.060, 0.317] |

**Closed with a negative result.** A simple logit multiplier fitted on the training side (about 1.01) beat the corrected student in all nine seed–panel pairs. The two-model oracle also trailed it on all three means. Keep [sharpened self](learning-geometry/sharpening/README.md) as a control. Intervals in these memory comparisons resample paired whole hosts or dates at 95%, conditional on the three fits.

**Learning a query on real text.** In a different [FineWeb-Edu experiment](learning-geometry/text/README.md), a 631,038-parameter decoder was frozen and a 64-parameter query trained for 64 updates. Held perplexity on 29,376 targets from 459 windows and 64 hosts went from 40.974 to 40.183 with gradient descent, 40.167 with Adam, 40.095 with a whitened gradient and 40.085 with Fisher. Fisher beat Adam in all eight paired seeds. Its final lead over whitening was uncertain. The methods matched training KL per update. They used different amounts of computation.

**Longer optimizer comparison.** On [98,304 fresh targets from 384 hosts](learning-geometry/duration/README.md), Fisher saved 4.342 [3.112, 5.744] millinats per token over the whitened gradient across updates 1–8. All 12 paired fits favored Fisher early. At step 256 the gain was −0.078 [−0.194, 0.028]. Only two fits still favored Fisher. This is evidence for faster learning per early update, with no resolved final gain.

**Learning the right axes.** In a [controlled experiment](learning-geometry/orientation/ORIENTATION.md) across 512 paired streams, a fourth moment of the training inputs revealed a hidden orientation. Under reciprocal rescaling, compact quadratic excess binary log loss fell from 52.82 to 1.99 millinats with SGD and 112.37 to 2.37 with Adam. Correcting coefficient length alone gave 52.35 and 109.28. The direction estimator assumes a nonzero moment with known sign. This tests a specific mathematical mechanism. None of these results establishes a general pretraining advantage over matched dot attention.

### Can a better memory predictor teach a better decoder?

**Frozen decoder, fresh publisher.** On [85 Programming Historian lessons](FORECAST_BLEND.md), 1,009 windows and 119,083 tokens per seed, the copy-share average passed all six planned comparisons. The two matched split mixtures scored 24.802 and 24.800 vs 24.913 and 24.885 for the same-family pairs. Scores below are perplexities, lower is better.

| Test | Decoder | Fixed copier | Learned | Peak | 50–50 average |
|---|---:|---:|---:|---:|---:|
| Programming Historian | 34.662 | 26.501 | 24.913 | 24.885 | **24.801** |

**Decoder alone after 128 further updates.** [Nine training arms](DECODER_TEACHER.md) used the same 121,491 targets from 128 articles, with the same optimizer start per seed. Previously examined panels. The blended teacher beat ordinary training and lost to self-distillation in every row. A fixed copier teacher did best after continuation on DataCite.

| Test / targets per seed | Before | Ordinary | Frozen self | Fixed copy teacher | Blend teacher |
|---|---:|---:|---:|---:|---:|
| Web / 53,999 | 35.576 | 36.387 | 36.067 | 36.168 | 36.158 |
| APNIC / 68,510 | 40.067 | 38.874 | 38.740 | 38.815 | 38.818 |
| DataCite / 36,896 | 48.125 | 47.230 | 46.978 | 46.937 | 47.058 |

**Checkpoint transfer.** [An unlabeled mapping](GATE_TRANSPORT.md) recovered most of the loss from reusing a gate. Remaining gaps of 1.417, 1.076 and 1.258 millinats per token failed the one-millinat rule. [Fisher weighting](FISHER_FORECAST.md) improved reference KL on all three panels and worsened actual Web loss by 2.028 [1.191, 2.860]. These are readout tests and a small continued-training study. There is no matched radial versus dot comparison here.

### How did the gates change during another 128 decoder updates?

[Learning curves and paired score changes](GATE_LEARNING.md) on three previously examined sources. Perplexity runs from decoder step 8,704 to step 8,832. Each endpoint gets its own gate fit and calibration with the same data budget. Half averages the two probabilities. Lower is better.

| Source | Targets per seed / groups | Decoder only | Fixed copier | Learned | Peak | Half |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb-Edu diagnostic | 53,999 / 64 | 35.671 → 35.576 | 27.253 → 27.329 | 25.605 → 25.416 | 25.336 → 25.395 | 25.363 → 25.301 |
| APNIC | 68,510 / 44 | 40.209 → 40.067 | 28.947 → 29.072 | 26.950 → 26.847 | 26.698 → 26.827 | 26.706 → 26.721 |
| DataCite | 36,896 / 31 | 48.130 → 48.125 | 28.323 → 28.434 | 25.959 → 25.827 | 25.489 → 25.624 | 25.566 → 25.586 |

**Exposure audit.** During the older 128-step continuation, 899–921 of 1,024 windows per seed had already appeared in the preceding 512 steps. The 124,154 positions count exposures. Peak’s lead shrank on each source. By the final checkpoint, Half beat both endpoints on Web and APNIC. Its advantage over Peak on DataCite remained uncertain. These are exploratory readout comparisons. Neither readout trained the decoder.

### What should the copy gate see?

[Replace two inputs and fit again](GATE_CUES.md) on the same frozen decoder and edited votes. Perplexity is the exponential of mean token loss across three paired seeds. Lower is better. The first four panels had already been examined. The final row is the independent publisher. Compare within rows.

| Panel | Targets per seed / groups | Learned cues | Votes | Stock mix | Before tilt | Peak and concentration | Drop both |
|---|---:|---:|---:|---:|---:|---:|---:|
| FineWeb-Edu diagnostic | 53,999 / 64 | 25.416 | 25.462 | 25.631 | 25.640 | 25.395 | 26.763 |
| APNIC | 68,510 / 44 | 26.847 | 26.797 | 27.008 | 27.047 | 26.827 | 28.256 |
| DataCite | 36,896 / 31 | 25.827 | 25.660 | 26.032 | 26.046 | 25.624 | 27.504 |
| The Public Domain Review | 95,047 / 65 | 35.247 | 35.281 | 35.471 | 35.448 | 35.155 | 36.516 |
| The Appendix | 120,597 / 84 | 32.787 | 32.809 | 32.990 | 32.983 | **32.730** | 34.147 |

The largest vote and sum of squared votes gained 1.728 millinats per token over learned cues on The Appendix. The interval adjusted for five contrasts was [+0.192, +3.397]. Only that replacement passed the improvement rule. The direct vote entropy comparison remained unresolved. The frozen decoder alone scored 42.655. A secondary average of the two gates scored 32.655. [Decision rules](GATE_CUE_PROTOCOL.md) · [Breakdown and limits](GATE_CUES.md) · [Bound on further tuning of the blend](CUE_OPTIMUM.md)

### Which words should the gate trust?

[Four fitted gates](MATCHED_GATES.md) with the same frozen decoder, 14 coefficients with [training design rank 13](MIXTURE_SPECTRUM.md#fourteen-coefficients-and-thirteen-directions), the same training data and calibration, and three paired seeds. Perplexity is the exponential of mean token loss, lower is better. Compare within each row. Only the last panel was new.

| Panel | Targets per seed / groups | Free | Floor | Reweighted mix | Original votes |
|---|---:|---:|---:|---:|---:|
| FineWeb-Edu diagnostic | 53,999 / 64 hosts | 25.490 | 25.457 | 25.468 | **25.416** |
| APNIC | 68,510 / 44 groups | 26.827 | **26.801** | 27.118 | 26.847 |
| DataCite | 36,896 / 31 groups | 25.740 | **25.726** | 26.191 | 25.827 |
| Public Domain Review | 95,047 / 65 dates | 35.437 | 35.407 | 35.415 | **35.247** |

Only the essays had a winner by the prespecified rule. Original votes beat free by 5.362 millinats per token [3.263, 7.439], adjusted across six pairs. **Benefit** — the paired gate and votes improved word prediction. **Cost** — hits got worse, and the gate still needed inputs computed from the learned distribution in this implementation. Whether those features are necessary remains open. The [exploratory swaps](GATE_SWAP.md) show that changing either part alone can hurt.

In a separate [one-pass optimizer test](GATE_ADAM.md) on the same 53,999 diagnostic targets, the token Fisher gate reached 25.8954 perplexity against 25.9273 for movement-constrained batch Adam and 25.4826 for tuned Adam. The five-control rule failed. Replaying tuned Adam’s changes gave 25.4814 versus 25.4826, with no clear advantage. Only the gate was trained.

### From-scratch switching-source pilot

At **73,728 matched next-token targets per fit**, a nearly parameter-matched GRU lowers expected NLL against widened dot by **−0.01443 [−0.01929, −0.00993] nats/token** on fresh length-48 sequences and **−0.06810 [−0.08211, −0.05516]** on the length-96 prior-and-boundary shift. Learned-bank KAM and widened dot remain close. All models are trained from scratch on a generated source. [Scores, state trajectories, and reproduction](../../scripts/replay_inputs/recurrent_pretraining_pilot/RESULT.md)

### Reliability and state revision on a generated source

A seven-parameter signed-product recurrence reaches **0.00022 nats** of regret per next-state prediction above the exact filter on unseen reliability-by-hazard combinations. The matched additive gate reaches **0.04429**, a paired gap of **0.04407 [0.04299, 0.04515]** and the scalar GRU reaches **0.01646**. Using unseen hazards and confidence profiles at twice the training sequence length, the signed product reaches **0.00120**. A controlled reliability edit and a frozen feature removal localize the response to the signed terms. [Five paired seeds, learning figure, CPU replay, and Lean proofs](../../scripts/replay_inputs/reliability_filter_learning/RESULT.md)

With hidden source reliability and audit evidence, the signed-product reader reaches **0.00955 nats** of excess next-state loss on held revision–audit combinations, versus **0.01523** for a 474-parameter matched GRU. The paired gap is **0.00568 [0.00374, 0.00762]**. On steps where audits dispute the public badge, the gap is **0.00996 [0.00443, 0.01550]**. [Five-seed comparison, learned trust trajectories, and causal audits](../../scripts/replay_inputs/hidden_source_reliability/RESULT.md)

On **3,072 further paired histories** with frozen checkpoints, the gap favors the signed gate by **0.00631 [0.00423, 0.00840]** nats with clean audits and favors the GRU by **0.00743 [0.00315, 0.01172]** with randomized audit signs. The exact oracle knows the audit error rate. [Audit-noise transfer, controls and figure](../../scripts/replay_inputs/hidden_source_reliability/verification_shift/RESULT.md)

The quality-aware re-fits have **498 matched parameters** and condition on the audit error rate. Across the 15% and 30% held error levels, the raw-minus-scaled signed contrast is **−0.00015 [−0.00026, −0.00003]** nats. At chance audit quality, erasing the audits changes forecasts by exactly zero in the scaled arm and by **0.721 percentage points** on average in the raw signed arm. [Audit quality, failure case and invariant](../../scripts/replay_inputs/hidden_source_reliability/quality/RESULT.md)

When the auditor’s error rate is hidden, **581-parameter matched readers** barely improve on a 0.25 auditor Brier reference on held same-event reviews. The explicit quality head scores **0.24602**, the signed-tally head **0.24592**, a separately fitted agreement counter **0.16617**, and the exact oracle **0.16212**. Copied errors worsen the counter to **0.27572**. Training with the counter misses the registered factual gain over the signed-tally control, and the oracle gains only **0.000068 nats per fact** from knowing the true auditor type on fresh same-event histories. [Five paired fits, calibration and counter interventions](../../scripts/replay_inputs/hidden_source_reliability/latent_auditor/RESULT.md)

### Joint belief under correlated source errors

On **3,072 generated episodes with an unseen badge pair**, the matched 121-parameter filters incur **0.00216** nats per step of regret for joint state and **0.01808** for independent marginals, a gain of **0.01592 [0.01523, 0.01661]** across five paired fits and shared held episodes. The equal-parameter GRU incurs **0.09821**. The joint filter's gain over the factorized filter is **0.02412 [0.02288, 0.02536]** at twice the sequence length with more persistent common errors. A frozen cross-moment removal costs **0.01487 [0.01444, 0.01530]** nats on the unseen pairing. The matched edit at steps without an orientation audit leaves the immediate prediction unchanged. [Generated learning curves, causal edit and five Lean statements](../../scripts/replay_inputs/joint_source_reliability/RESULT.md)

### Real GDP forecast revisions with held-out source IDs

On **3,342 pairs from 63 held-out survey IDs over 28 target quarters**, a 1,150-parameter GRU earns **0.67470** nats per pair against **0.78709** for the matched signed gate. The GRU advantage is **0.11240 [0.00831, 0.27856]** with quarter-block uncertainty, and **0.02867** descriptively when omitting 2020 Q2 and Q3. Adding dated source error histories yields **−0.00056 [−0.00193, +0.00057]** nats of gain in the empirical historical probability reference. Both trained models respond to swapping the error histories without a reliable held loss improvement from keeping the right history. [Transfer benchmark, five seeds, and provenance interventions](../../scripts/replay_inputs/native_gdp_source_trust/RESULT.md)

The frozen GDP readout test lowers held log loss from **0.78709** to **0.67243** by clipping the signed pathway’s revision to one annualized growth point. The gain is **0.11467 [−0.00264, +0.29749]** with four-quarter blocks. The matched GRU remains at **0.67470**. [Frozen interventions and quarter calibration](../../scripts/replay_inputs/native_gdp_source_trust/FROZEN_RESULT.md)

### Training a capped signed gate on fresh consumption revisions

Five paired seeds across four held-ID folds compare 1,150-parameter readers on 2,563 real consumption forecast pairs. On the **1,051 large-revision pairs across 25 quarters**, the capped gate reaches **0.72875** nats per pair, the uncapped gate **0.86233**, and the matched GRU **0.73730**. The capped gains over uncapped and GRU are **0.13358 [−0.05586, +0.45868]** and **0.00854 [−0.00316, +0.02206]**, respectively. The preregistered criteria remain unmet. The cap lowers shock-quarter confidence on errors, while the uncapped gate has lower mean loss on large revisions outside 2020 Q2–Q3. [Calibration trajectories, paired results and replay](../../scripts/replay_inputs/capped_consumption_revisions/RESULT.md)

### Adaptive cap on fresh residential investment revisions

On **545 shock pairs from 16 held quarters**, the adaptive signed gate reaches **0.66192** nats per pair, compared with **0.67007** for a fixed cap, **0.85679** for the uncapped gate, and **0.69600** for a matched GRU. The gain against GRU is **0.03409 [0.00094, 0.07614]**, meeting the primary criterion. The gain against the fixed cap is **0.00815 [−0.00262, +0.02025]**. Across **1,898 ordinary revisions**, the uncapped model has the lowest loss (**0.81267** versus **0.86537** for adaptive). [Five-seed comparison, shock definitions and calibration plots](../../scripts/replay_inputs/adaptive_residential_revisions/RESULT.md)

### Dev-selected shock-only cap on fresh business investment revisions

Development selects the 95th-percentile cutoff, **13.12–14.11** annualized growth points across folds. On **397 shock pairs**, the conditional cap scores **0.60741** nats per pair, versus **0.57737** always-adaptive, **0.57688** fixed-cap, **0.58240** GRU, and **0.70872** uncapped. The gate fails to retain always-adaptive shock performance **−0.03003 [−0.16824, +0.07916]**. It meets the ordinary-revision preservation criterion against uncapped with a gain of **0.00073 [−0.00522, +0.00698]**. The gate clips 43% of the held shock pairs and zero ordinary pairs. [Development seal, matched results and calibration](../../scripts/replay_inputs/shock_only_business_revisions/RESULT.md)

### Soft versus hard gating on fresh federal-spending revisions

On **490 shock pairs across 23 held quarters**, the dev-tuned soft gate scores **0.68236** nats per pair, versus **0.68056** hard, **0.68955** always-adaptive, **0.69632** fixed-cap, **0.80446** uncapped, and **0.72940** GRU. The soft-minus-hard loss advantage is **−0.00180 [−0.01779, +0.01322]** and the gain against always-adaptive is **+0.00719 [−0.00997, +0.02844]**. Both miss the prespecified improvement criterion. On ordinary revisions the soft gate scores **0.71388** versus **0.70977** uncapped and misses the preservation criterion. [Development selection, matched controls and calibration](../../scripts/replay_inputs/soft_cap_federal_revisions/RESULT.md)

### Learned blend on fresh state and local spending revisions

On **716 shock pairs from 24 held quarters**, learned blending scores **0.55621** nats per pair versus **0.55308** hard, **0.57138** fixed-form soft and **0.50294** matched GRU. The paired shock gains over hard and fixed-form soft are **−0.00313 [−0.01090, +0.00437]** and **+0.01517 [−0.00539, +0.03976]**. Neither meets the primary criterion. At fixed learned weights, restoring the initial blend changes shock loss by about **0.00014** nats per pair. On ordinary revisions, learned scores **0.78017** versus **0.74207** GRU. [Development controls, coefficient trajectories and calibration plots](../../scripts/replay_inputs/learned_blend_local_revisions/RESULT.md)

### Tropical cyclone forecast revisions with held-out model families

On **1,378 pairs from 28 later storms**, a retrospective NHC early-guidance comparison gives **0.67209** nats per pair with audit errors masked and **0.66954** with errors visible. The gain **0.00254 [−0.00964, +0.01517]** misses the registered threshold. Swapping matched histories moves probability forecasts by **3.55 percentage points** on average. Earlier operational advisory centers supply history features, and later best tracks supply the targets. [Forecast cases, scope, reproducibility and Lean](../../scripts/replay_inputs/nhc_track_revision_trust/RESULT.md)

### ECB inflation forecast revisions with held-out respondents

On **2,564 pairs across 20 target months**, current and earlier forecast geometry yields **0.78527** nats per pair. Adding previously published forecast errors raises loss to **0.79468**. The gain is **−0.00941 [−0.01506, −0.00375]** over five target-year blocks. Both models rank the closer forecast on about 59% of pairs, while the 50/50 probability reference scores **0.69315**. Exchanging matched error histories moves predicted probabilities by **2.43 percentage points** on 789 pairs, with uncertain loss change. [Independent source and calendar splits, calibration and replay](../../scripts/replay_inputs/ecb_inflation_revision_trust/RESULT.md)

### Can native evidence expose common source errors?

On **216 cycles from 28 held storms**, the model-lineage covariance reference scores **10.61014** nats per position case, with the same point forecast as the pooled control at **10.60865**. The paired gain **−0.00149 [−0.01707, +0.01394]** misses the registered threshold. Swapping family labels at fixed tracks and weights changes loss by **+0.01447 [−0.00295, +0.02953]**. Every held family pairing introduces one source family absent during calibration. [NHC lineage test, figure and Lean identities](../../scripts/replay_inputs/nhc_ensemble_lineage/RESULT.md)

Separately, **11 of 36** AVeriTeC training claims screened for same-question cross-host evidence had enough recoverable text for both sources. The coverage gate required 24 before adjudication and predictor fitting. Different hosts alone do not establish distinct evidence origins. [Outcome-blind archive coverage](../../scripts/replay_inputs/averitec_archive_lineage/RESULT.md)

### Duplicate-record memory on held book text and WikiText

On **409,600 raw PG-19 targets from 100 books**, the grouped and flat caches give **2.82781** and **2.82784** nats per byte on untouched text, versus **2.97901** for the memory-free decoder. On **34,705 conflict targets**, repeating one existing record to 16 instances gives a grouped gain of **0.04603 [0.03961, 0.05299]** against flat memory. The group rule exactly restores the clean prediction at frozen weights. On historical WikiText, the clean grouped score **2.07029** improves over memory-free **2.10559**, while a recent-context count baseline trained on the same bytes reaches **1.48009**. All nine neural fits match 45,905 parameters and 2,097,152 targets. [L4 and CPU replay, source conditions, Lean, and interventions](../../scripts/replay_inputs/duplicate_record_text_memory/RESULT.md)

### Learned near-copy grouping on NEWS-COPY and PAWS-Wiki

Across **167 held NEWS-COPY panels**, adding an alternate OCR version of a distractor gives **0.24800** nats per panel for learned complete-link grouping, **0.29992** for normalized edit similarity, and **0.22608** for the annotated-origin oracle. The learned gain over edit similarity is **0.05192 [0.03456, 0.07048]**. On the matched addition of a genuinely distinct report, learned grouping falsely merges **31/167** panels and raises loss **0.00974 [0.00101, 0.01930]** versus flat, failing the safety gate. Applying the frozen learned cutoff to PAWS-Wiki links **3,734/4,464** non-paraphrases. [Held routing, semantic shift, and Lean group checks](../../scripts/replay_inputs/near_copy_link_safety/RESULT.md)

### Changed values on WikiFactDiff

On **1,763 subject- and relation-held WikiFactDiff changes**, the frozen SiLU surface gate accepts **1,730/1,763** alternate-wording stale copies and falsely groups **145/1,763** actual changes. It fails the 1% false-merge limit. Supplied origin and typed value keep all changes distinct and make the controlled read exactly invariant in **5,289** stale-copy interventions. Loss on alternate-wording copies is **0.51083** nats for typed grouping, **0.55535** for SiLU and **0.69315** with no grouping. The old and new values come from package annotations. Copy variants and read weights are controlled. [Frozen protocol, held scores, figure and Lean proofs](../../scripts/replay_inputs/wikifactdiff_payload_veto/RESULT.md)

### Selective reading on CLARK-News revisions

With two candidate values supplied, the local-context reader gets both values right on **18/31** held revision pairs versus **12/31** for unique literal mentions. It incorrectly certifies equality on **3/31** changed pairs versus **0/31** and fails the frozen merge condition. In a matched removal test over **62** articles, correct local-context certifications fall from **47/62** with an unrelated span removed to **25/62** with the annotated evidence removed. The paired difference is **35.48 [22.58, 48.39] percentage points**. The retrospective split holds subjects, relations, article hashes, and publisher hostnames out of calibration. [Protocol, held scores, and proofs](../../scripts/replay_inputs/clark_selective_value/RESULT.md)

### Dated GrowOVER value reads

On **221 held December revision pairs**, the additive head reads both answers correctly on **212/221** with constructed competing mentions, versus **169/221** for calibrated frozen QA. Matched SiLU changes paired coverage by **−0.75 [−2.41, +0.75] percentage points** and fails the merge gate. A longer converged refit gives **+0.45 [−1.21, +2.21]**. On unmodified witnesses, the unique-literal control leads at **208/221**. Only 13 native pairs include a competing mention. Inputs contain two known candidate values. [Held scores, optimization and score geometry](../../scripts/replay_inputs/growover_selective_read/RESULT.md)

### Same-paragraph time swaps on TimeQA

On **127 held pairs**, both values occur in one native paragraph. Joint year-and-QA scoring gets both dates right on **63/127**, versus **46/127** for frozen QA, **59/127** for local years, and **64/127** for independent pooling. Joint improves on frozen QA by **13.39 [7.03, 20.31] percentage points** and misses the registered advantage over local years. Independent pooling changes one decision at the same cutoff. Removing years rather than matched unrelated words reduces correct joint reads by **42.22 [32.45, 52.25] points** across 90 eligible pairs. [Held scores, score geometry, and Lean proofs](../../scripts/replay_inputs/timeqa_mention_binding/RESULT.md)

### Whole-article repeated mentions on TimeQA

On **381** held pairs, joint date-and-meaning pooling reads both values on **202/381**, versus **197/381** for independent pooling and **203/381** for independent pooling at the joint cutoff. On **56** pairs with separate dated mentions, joint gives **47/56**, independent **46/56**, and local years **49/56**. Joint minus independent is **+1.79 [−3.70, +8.77] percentage points**, missing the frozen criterion. Date-feature swaps change **11/190** eligible joint decisions and have no demonstrated accuracy cost. [Full scores, causal comparison, and Lean geometry](../../scripts/replay_inputs/timeqa_whole_article/RESULT.md)

### Native next-byte prediction with a date-aware cache

On **368,384** held TimeQA text bytes, the 37,600-parameter decoder has **2.53172** nats/byte, the lexical cache **1.94924**, the date cache **1.94939**, and matched-exposure five-byte counts **1.55162**. Date versus lexical gain is **−0.00015 [−0.00023, −0.00007]**. Every learned date coefficient is zero, and doubling true date-aligned mass under frozen weights raises NLL on **30,347** date-conflict targets. These are full-vocabulary byte scores on held articles. [Training curves, controls, and Lean proofs](../../scripts/replay_inputs/timeqa_native_byte/RESULT.md)

### Lexical memory and recurrent confidence on OpenStax

On **139,264** American Government and **262,144** U.S. History bytes, counts plus long lexical memory gain **0.07549 [0.06905, 0.08178]** and **0.09021 [0.08119, 0.09952] nats/byte** over counts alone. Both beat the short cache and their distant-record sham. The initial recurrent advantage over stateless calibration clears 0.005, while converged refits reduce it to **0.00199 [0.00122, 0.00276]** and **0.00207 [0.00127, 0.00290]**. Erasing the refitted state still worsens predictions. [Held results, gates, and optimizer audit](../../scripts/replay_inputs/openstax_recurrent_cache/RESULT.md)

### Frozen Bayesian cache trust on three new OpenStax books

The frozen Bayesian gate improves on the converged recurrent gate by **0.01023 [0.00938, 0.01114]** nats/byte in Economics, **0.00995 [0.00846, 0.01152]** in Philosophy and **0.00904 [0.00815, 0.00991]** in Writing. It also beats the converged stateless gate in each book and passes the registered transfer criterion across **540,672** held bytes. A fixed prior, Bayes without switching, and a matched far-value permutation all worsen loss. [Held counts, gate derivation, and Lean proofs](../../scripts/replay_inputs/openstax_bayes_switch/RESULT.md)

### Frozen Bayesian cache trust on literary prose

On **1,395,328 next bytes** from 207 chapters outside OpenStax, the frozen rule improves on the converged recurrent gate by **0.00833 [0.00776, 0.00890]** in Austen, **0.00898 [0.00821, 0.00974]** in Melville, and **0.00858 [0.00758, 0.00970]** in Douglass, in nats per byte. It also clears the 0.005 threshold over the stateless comparator in all three works. In a shared-text stress replay starting from 1% versus 99% trust, the largest log-odds separation at byte 64 is **0.000106**. This experiment holds both prediction experts fixed. [Held scores, transition derivation, Lean audit, and figure](../../scripts/replay_inputs/gutenberg_bayes_switch/RESULT.md)

### Prefix-conditioned cache trust on official judicial prose

Across **382,976 held bytes** in 48 case-disjoint opinions, a conditionally learned Bayesian transition changes loss versus frozen Bayes by **+0.00004 [−0.00024, +0.00031]** and **−0.00012 [−0.00039, +0.00013]** nats/byte in gain units. Both miss the registered advance criterion. Rotating covariates raises loss by **0.00354** and **0.00326**. A matched eight-parameter log-odds recurrence scores best, at **1.49547** and **1.52547** nats/byte, while the fitted recurrence remains contractive across the full prefix-feature cube. [Held scores, trajectories, source receipts, and Lean checks](../../scripts/replay_inputs/conditioned_cache_trust/RESULT.md)

### Equal-candidate memory scoring on Federal Reserve minutes

On **131,072 held next bytes** from 16 meetings, score interactions gain **0.00040 [−0.00001, 0.00075]** and **0.00041 [0.00025, 0.00056]** nats/byte over smoothed fixed lexical scoring. Compared with a matched separable residual, the gains are **0.00086** and **0.00097**, below the registered practical criterion. Safety smoothing alone saves **0.00804** and **0.00575**. At fixed Bayesian trust, a hindsight oracle using the very same candidates has **0.1991** and **0.2019** nats/byte of immediate headroom. [Held results, prior-state restoration, score geometry, and Lean](../../scripts/replay_inputs/learned_memory_read/RESULT.md)

### Matched contextual memory reads on Federalist essays

On **128,512 held next bytes** from 16 essays, a **1,025-parameter** SiLU reader gains **−0.000010 [−0.000069, +0.000059]** and **+0.000075 [−0.000012, +0.000167]** nats/byte over the longer lexical control. Its gain versus the matched identity reader stays within **0.000003** in both author panels. Held row-centered residual scores correlate at **0.996** between SiLU and identity. Shuffling outer contexts raises SiLU loss slightly, and a hindsight oracle with identical candidates and fixed trust saves **0.210** and **0.220** nats/byte. [Held loss, training curves, score geometry, and Lean checks](../../scripts/replay_inputs/contextual_memory_read/RESULT.md)

### Subword occurrence writes on held books

Across **65,280 GPT-2 subwords** from 85 chapters or stories, all three books pass the support audit. The same-candidate hindsight oracle gains **0.190–0.207 nats/subword** over the fixed clause read. Development selects the zero-gain occurrence write in every seed. The matched token-type prototype gains **0.00045–0.00056** over that occurrence arm with the count expert. With frozen DistilGPT-2, the calibrated fixed clause cache lowers held loss by **0.04594–0.06239 nats/subword**, and the two learned writes add no gain. [Held loss, perplexity, mechanism controls, and Lean proof](../../scripts/replay_inputs/subword_occurrence_write/RESULT.md)

### Count-trained versus decoder-trained subword writes

On **54,528 held GPT-2 subwords** from 72 units in Brontë, Wells, and Thoreau, both training experts select the zero-residual occurrence write in every paired seed. The cross-expert occurrence contrasts are zero despite substantial gradient reweighting during training. The fixed cache still improves frozen DistilGPT-2 by **0.03619**, **0.04307**, and **0.01593** nats/subword. [Held crossing, preprocessing seals, and Lean gradient checks](../../scripts/replay_inputs/subword_expert_cross/RESULT.md)

### Retained-record subword prediction

Across **63,744 GPT-2 subwords** from 83 held chapters in Wilde, Stoker, and Dana, retaining the previous lookup's record lowers loss by **0.01119**, **0.01079**, and **0.00956 nats/subword** relative to the fresh fixed cache. Perplexity moves from **34.65 to 34.26**, **50.45 to 49.91**, and **54.62 to 54.10**. Independent coupling preserves both token marginals and loses **0.00469–0.00665 nats/subword** relative to retaining the record after both arms calibrate on development. All six primary paired chapter intervals exclude zero. The decoder stays frozen. [Held contrasts, causal audit, and Lean proof](../../scripts/replay_inputs/subword_span_filter/RESULT.md)

On **12,288** subwords from 16 Federal Reserve meeting minutes published after the pinned decoder revision, the same frozen filter decreases loss by **0.05000 [0.03501, 0.06501]** in 2024 and **0.03833 [0.02618, 0.05186]** in 2025. Perplexity moves from **28.69 to 27.29** and **29.12 to 28.03**. The gains over independently coupled records are **0.02940** and **0.02488** nats per subword. [Frozen transfer, meeting bootstrap and audits](../../scripts/replay_inputs/subword_span_filter/modern/RESULT.md)

### Jointly trained retained-record memory on intact text

Three paired 6.85M-parameter subword decoders per arm see **1,048,576 targets** each. On **107,520 held subwords**, retained record identity improves mean NLL over separately trained independent coupling by **0.04162**, **0.05207**, and **0.02066 nats/subword** on 2022 minutes, 2023 minutes, and pooled books. Perplexity moves from **456.62 to 438.01**, **376.68 to 357.57**, and **651.79 to 638.46**. The preregistered all-seed gate fails because one pooled-book seed loses **0.00036**. Replacing only identity at the retained checkpoint worsens NLL in every panel and seed. [Controls, perplexity, curves, and formal risk bound](../../scripts/replay_inputs/retained_joint/RESULT.md)

### Fixed backoff for retained-record memory

With no held fitting, a **3.125%** independent backoff reduces small-decoder loss over hard retention by **0.00363 [0.00096, 0.00659]** on 12,288 Canadian deliberation subwords and **0.00661 [0.00549, 0.00778]** on 86,016 book subwords, averaging the crossed component cells. Both cohorts clear the registered gate. Frozen DistilGPT-2 shows no resolved all-token improvement over hard retention. Crossing the small fits under the same independent read assigns more of the mean difference and seed variation to the decoder than to the cache scalars. [Perplexity, causal controls, and Lean decomposition](../../scripts/replay_inputs/retained_cross/RESULT.md)

### Decoder and memory-gate crossover on intact subwords

Across **141,824** held subwords, transplanting the approximate small-model gate pair into frozen DistilGPT-2 changes its 3.125% backoff benefit by **+0.00003** nats/subword on 2021 FOMC minutes and **+0.00017** on pooled books. Both miss the registered gate-only rescue. With the same gates and reads, the current-token decoder swap explains **0.00440** and **0.00523** nats/subword of the small-versus-stronger difference in backoff gain. The previous-token expert accounts for **0.00071** and **0.00102**. [Factorial, dose curves, and Lean proof](../../scripts/replay_inputs/gate_factorial/RESULT.md)

### Adaptive backoff with a frozen stronger decoder

On **44,544 held subwords**, neither prefix-only rule reaches its predeclared gain over a tuned constant and a support-only control. The learned gate changes loss versus hard retention by a gain of **−0.000129** on 2026 FOMC minutes and **+0.000174** on pooled books. A no-fit teacher optimizer gives **−0.001211** and **+0.000434**. Hard-retention perplexity is **28.1195** and **57.2033**. The supported learned fraction is nearly constant, while the sign of the teacher's high-slope bin effect reverses across the two cohorts. [Held results, calibration, and Lean proof](../../scripts/replay_inputs/adaptive_backoff/RESULT.md)

### Matched pretrained adapters and physical layer audit

On **45,376** fresh ordinary subwords, retained training plus its read leads the independent fit and read by **0.015495** nats/subword on UK minutes and **0.003291** on pooled nonfiction. With the retained read fixed in both fits, the gains shrink to **0.000182** and **0.000149** and fail the registered training criterion. The unadapted pretrained decoder with retained memory has lower perplexity than every adapted arm at that same read. Physical layer removals recover its scores exactly. [Matched likelihood, effective weight geometry, and layer controls](../../scripts/replay_inputs/common_pretrained_identity/RESULT.md)

### Anchored memory-contrast training

On **31,936 held subwords**, all three paired signed-contrast fits select the frozen initialization. Forcing 1,024 updates changes held retained-read perplexity from **33.5269 to 33.5278** on the Bank of England minutes and from **64.6115 to 64.6017** on the books, below the registered gain. The proper KL-anchored controls improve the minutes and regress on pooled books. On opened development data the difference between the two read gradients is **4.63–5.07%** as large as the independent gradient. [Held scores, gradient geometry, and Lean counterexample](../../scripts/replay_inputs/contrastive_adaptation/RESULT.md)

### Conditional successor ranking with a frozen decoder

On **74,816 previously opened subwords**, prefix geometry recovers a small fraction of the available gain from reweighting compatible records. Cross-fitted OpenStax perplexity moves from **24.18015 to 24.17516**, and the UK minutes move from **37.53278 to 37.52321**. The pooled book loss gain is **0.000028 [−0.000018, +0.000082] nats/subword**. Development misses the advance threshold. Within the same score cap a hindsight oracle retains **94–95%** of the unrestricted ceiling. [Opened scorecard, calibration, and Lean invariants](../../scripts/replay_inputs/conditional_successor/RESULT.md)

### Contextual successor ranking on fresh sources

On **61,952 fresh subwords**, contextual scoring changes prefix-only perplexity from **31.91278 to 31.89522** on 2023 Bank of England minutes. The paired gain is **+0.000551 [0.000266, 0.000865] nats/subword**. The edited-history control reaches **31.89250** and the pooled book gain is **−0.000038 [−0.000235, +0.000141]**. The registered transfer decision fails. At fixed weights, zeroing the layer-4 input costs **0.000587 [0.000287, 0.000932]** on minutes. [Frozen comparison, fixed-weight interventions, and Lean derivation](../../scripts/replay_inputs/contextual_successor/RESULT.md)

### Fixed-weight context-length interventions

On the already opened **61,952** contextual-transfer targets, masking the historical key to six tokens raises 2023 UK minutes perplexity from **31.89522 to 31.95294**. Masking both query and key yields **31.91393**. Replacing the older key text with another genre yields **31.89396**. The paired six-key cost on minutes is **0.001808 [0.001232, 0.002384] nats/subword**, while pooled books have **0.000208 [−0.000065, 0.000490]**. [Dose curve, crossed interventions and Lean identity](../../scripts/replay_inputs/contextual_successor/history_dose/RESULT.md)

### Matched-length training and independent contextual transfer

On **47,616 fresh subwords** after matched three-seed training, the frozen full-context scorer gains **0.000507 [0.000328, 0.000680]** nats/subword over the lexical fit on ECB accounts, and **0.000636 [0.000347, 0.000972]** on the two books pooled. Both panels pass the registered rule. ECB perplexity moves from **33.16184 to 33.14504**, and Keller supplies **94%** of the pooled book improvement. Short and agreement-penalized scores missed the opened commissioning gate. [Learning curves, per-title transfer and Lean checks](../../scripts/replay_inputs/regime_matched_successor/RESULT.md)

### Checkpoint portability and candidate coverage

On the previously opened **47,616** transfer targets, the GPT-Neo-native refit gains **0.000514 [0.000194, 0.000899]** nats/subword on ECB accounts and **0.000332 [0.000190, 0.000493]** on pooled books. Both pass the practical gate. Moving the unchanged Distil coefficients to Neo features and probabilities gains **0.000176** and **0.000124**, below threshold. Under the original frozen Distil read, increasing the list from 12 to 24 slots gains **0.005001 [0.002362, 0.007793]** on ECB and **0.001694 [0.000686, 0.002792]** on books. [Full crossing, fixed-read coverage and Lean checks](../../scripts/replay_inputs/contextual_portability/RESULT.md)

### Fresh scale transfer and crossed memory capacities

On **86,016 fresh subwords**, widening just the current read from 12 to 24 slots improves DistilGPT-2 fixed-read likelihood by **0.046527 [0.035167, 0.057587]** nats/subword on RBA transcripts and **0.002602 [0.001850, 0.003377]** on pooled books. RBA perplexity moves from **48.40340 to 46.20292**. Whitespace contributes **89%** of the transcript gain, with a positive gain on speech prose. GPT-Neo reproduces current-only gains of **0.002376** and **0.002476**. Its frozen scale correction falls short of the transfer gate on both panels. [Crossed capacities, paired results, and Lean identity](../../scripts/replay_inputs/fresh_scale_capacity/RESULT.md)

### Formatting-controlled transcript capacity

On **7,316 aligned speech targets** across **seven fresh 2026 RBA conferences**, widening the current list from 12 to 24 with the retained list fixed at 12 improves flattened-text NLL by **0.007522 [0.002378, 0.014741]** nats/subword for DistilGPT-2 and **0.003403 [0.001185, 0.005622]** for GPT-Neo. Both pass the registered rule. Selected-target perplexity moves from **52.9498 to 52.5530** and **35.3631 to 35.2429**. The paired effects of flattening and of the equal-dose seam location have intervals spanning zero. [Paired formats, all capacities, and Lean derivations](../../scripts/replay_inputs/transcript_format/RESULT.md)

### Learned width selection on independent documents

On **32,768 held subwords** from eight 2025 FOMC press conferences and eight new book titles, a prefix-only blend fails the registered gain over current width 24 on both frozen backbones. Gain in nats/subword is **−0.001312 [−0.002985, +0.000118]** for FOMC and **−0.001884 [−0.003578, −0.000467]** for books on DistilGPT-2. On GPT-Neo it is **−0.000486 [−0.000831, −0.000150]** and **−0.000348 [−0.000788, −0.000039]**. Fixed 24 beats fixed 12 in all four comparisons, while a target-aware width oracle improves over 24 by **0.002849–0.003761**. [Frozen protocol, perplexity, traces, and Lean checks](../../scripts/replay_inputs/width_selection/RESULT.md)

### Ordinary token loss with record versus token-group scores

On **23,040 targets** from seven fresh 2026 FOMC press conferences and eight new book titles, a six-parameter grouped read trained on ordinary likelihood improves over fixed width 24 by **0.000606 [0.000279, 0.000934]** and **0.000824 [0.000544, 0.001147]** nats/token for DistilGPT-2. GPT-Neo gains **0.000703 [0.000234, 0.001258]** and **0.000909 [0.000673, 0.001198]**. A same-size record scoring head yields almost identical gains. Every direct grouped-versus-record upper bound is below +0.000013, short of the registered +0.00025. Edited successor values explain part of the improvement under a fixed output-map intervention. [PPL, paired fits, causal edits, and Lean scope](../../scripts/replay_inputs/token_fiber_read/RESULT.md)

### Joint WikiText byte pretraining with a successor read

On **1,272,448 held bytes in 61 WikiText articles**, every fit uses **2,097,152 paired training targets**. NLL across three seeds is **2.472178 nats/byte** for local dot, **2.457398** for fixed lexical, **2.455924** for learned record scoring, and **2.455904** for learned grouped scoring. Grouped minus record gain is **0.000019 [0.000004, 0.000034]**, below the **0.001** practical threshold. A five-byte context count control trained on the same windows reaches **1.480840 nats/byte**. Removing the cache at inference raises the grouped model's loss by **0.015349 [0.013295, 0.017568]**. The publisher test is historical. [Scores, equal-exposure controls and training curves](../../scripts/replay_inputs/byte_joint_memory/RESULT.md)

### Distant lexical memory at a fixed 128-token input

On **18,432 held next tokens** from ten 2026 Commons debates and eight books, a width-24 bank spanning 2,048 tokens improves over a width-24 local bank by **0.064525 [0.044533, 0.095672]** in debates and **0.068332 [0.045388, 0.092524]** in books for DistilGPT-2. GPT-Neo gains **0.056211 [0.040858, 0.081647]** and **0.048132 [0.031427, 0.065721]**. All four registered tests pass, including a shuffled distant-value comparison. Native 512-token attention scores better, and adding the same wider cache helps it by **0.012279–0.032872 nats/token**. [Perplexity, causal restore, runtime scope, and Lean](../../scripts/replay_inputs/distant_local_read/RESULT.md)

### Matched distant-cache byte pretraining

All fits used 1,048,576 supervised bytes and three paired seeds. Held roles contain 290,912 WikiText bytes from 60 articles, 32,768 bytes from eight Senate issues, and 32,768 bytes from eight books. The two external cohorts use frozen WikiText fits.

| Arm | WikiText-103 | U.S. Senate | Gutenberg |
| --- | ---: | ---: | ---: |
| Short dot | 2.3375 | 2.8403 | 2.9219 |
| Wide dot | 2.4781 | 2.9755 | 3.0539 |
| Local cache | 2.3088 | 2.7610 | 2.8324 |
| Fixed distant cache | 2.1992 | 2.4489 | 2.6498 |
| Affine gate | 1.9412 | 1.9955 | 2.4609 |
| Product gate | 1.9362 | 2.0064 | 2.4618 |
| Selected byte count | 1.5214 | 2.2729 | 2.7569 |

| Paired NLL saved | WikiText-103 | U.S. Senate | Gutenberg |
| --- | ---: | ---: | ---: |
| Allocate 8 of 24 slots to distant evidence | +0.1096 [+0.0968, +0.1228] | +0.3121 [+0.2755, +0.3451] | +0.1827 [+0.1493, +0.2183] |
| Product over fixed distant cache | +0.2630 [+0.2415, +0.2850] | +0.4425 [+0.4181, +0.4669] | +0.1879 [+0.1523, +0.2294] |
| Product over affine | +0.0050 [+0.0037, +0.0061] | -0.0109 [-0.0125, -0.0091] | -0.0009 [-0.0045, +0.0024] |
| Product over wide dot | +0.5419 [+0.5059, +0.5779] | +0.9691 [+0.9071, +1.0267] | +0.5921 [+0.5016, +0.6896] |
| Wide over short dot | -0.1406 [-0.1449, -0.1362] | -0.1351 [-0.1464, -0.1224] | -0.1320 [-0.1402, -0.1224] |

The product arm passes over fixed in every cohort and over the parameter-matched affine control only on WikiText. It saves 0.0590, 0.0960, and 0.0552 nats/byte over a fixed vote and body with a dev-tuned scalar reserve. Paired correct-distant-value removal, frozen weights, and value shams establish direct use of the lexical bank. The count control remains strongest on WikiText, and the learned reads score lower loss on both external cohorts. [Full report with geometry and Lean derivations](../../scripts/replay_inputs/native_distant_pretraining/RESULT.md)

### Exact cache fallback on a strong count predictor

Both fresh cohorts contain **32,768 bytes** from eight independent sources. With fixed count predictions and an identical causal shortlist, preserving the base probabilities for missed bytes improves over the count model by **0.4298 [0.3770, 0.4921] nats/byte** on new Senate proceedings and **0.3203 [0.2967, 0.3432]** on Gutenberg. Against the tuned preserving scalar, gains are **0.1191** and **0.0081**. Unrestricted mixing scores better overall and loses **0.2229** and **0.1842** nats per active miss. Its extra aggregate gain comes from changing the probability assigned to cache membership. [Held score table, calibration, edits, and Lean](../../scripts/replay_inputs/support_preserving_cache/RESULT.md)

### A pointwise miss budget for cache membership

With a seven-byte count base and a shared frozen conditional ranker, a separate signed membership gate saves **0.01970 [0.01662, 0.02310] nats/byte** over exact fallback on **57,344 Wikipedia bytes from 56 articles** and **0.05098 [0.04041, 0.06382]** on **32,768 Senate bytes from eight issues**. The bound of **0.15 nats per miss** holds on clean and shifted banks. At the same cap it ties isotonic on clean Wikipedia and loses by **0.02287 nats/byte** in the Senate. The shifted Wikipedia loss rises above count. [Full comparison, confidence intervals, and Lean bound](../../scripts/replay_inputs/signed_cache_membership/RESULT.md)

An all-byte repair certifies at most **0.15 nats** of added loss per outcome. At equal protection it saves **0.03166 [0.02755, 0.03606] nats/byte** over uniform mixing on native Wikipedia (57,344 bytes) and **0.07818 [0.06627, 0.09047]** on native Senate text (32,768 bytes). In the separate fresh transfer test (32,768 bytes per cohort), source-aware verification improves +3 substitution accuracy to **83.45%** on Gutenberg and **85.43%** on Senate. It increases native loss over the unverified proposal by **0.11356** and **0.05711 nats/byte**, respectively, and fails the registered joint transfer criterion. [Held results, Lean, and reproduction](../../scripts/replay_inputs/cache_probability_floor/RESULT.md)

On the opened native WikiText and Senate panels, optimizing next-byte utility at fixed addresses improves the protected source-aware read by **0.00159 [0.00137, 0.00182]** and **0.00626 [0.00552, 0.00698] nats/byte** versus no reweighting, respectively. The same fit raises loss on the paired shifted banks. A label-aware bounded oracle on the native panels saves **0.03963** and **0.05124 nats/byte**. The six-feature authenticity and utility score directions have a negative centered cosine in all paired repeats. [Opened results, geometry, and Lean](../../scripts/replay_inputs/cache_probability_floor/utility/RESULT.md)

The frozen utility head transfers to **eight new Gutenberg books** and **eight Federal Register issues** at **32,768 bytes per cohort**. It lowers protected byte perplexity from **9.88594 to 9.73927** and **5.86186 to 5.82426**, respectively. Protected NLL gains are **0.01495 [0.01316, 0.01657]** and **0.00644 [0.00548, 0.00731] nats/byte**. The +3 stress edit retains a positive effect on books and reverses it on Federal Register. The all-byte added-loss cap remains 0.15 nats. [Held evaluation and receipts](../../scripts/replay_inputs/cache_probability_floor/utility/transfer/RESULT.md)

A learned fixed-dose reliability gate passes the mixed native/+3 gain criterion on three of four opened text panels and fails clean retention on three. Its equal-mix gains over the calibration-selected fixed blend are **0.00011** on WikiText, **0.00173** on Senate, **0.00490** on books and **0.00179 nats/byte** on Federal Register. Extra historical predictors do not consistently lead the matched query-only control. [Gate, endpoint oracle and Lean](../../scripts/replay_inputs/cache_probability_floor/reliability/RESULT.md)

With **1,048,576 byte targets per arm**, the jointly trained source-context score improves over the equal-parameter query-context model by **0.00257 [0.00216, 0.00294]** on the publisher WikiText test, **0.00261** on second WikiText, **0.00668** on books and **0.00584 nats/byte** on Federal Register. The publisher-test byte perplexity is **6.949** for the source score and **4.579** for the earlier seven-byte count reference on the same tape. The four panels are opened diagnostics. [Training, geometry, and held control comparisons](../../scripts/replay_inputs/joint_source_geometry/RESULT.md)

The frozen jointly trained score confirms on fresh nonfiction and later regulatory documents, saving **0.00606 [0.00537, 0.00666]** and **0.00483 [0.00414, 0.00553] nats/byte** over matched query context. All three seeds are positive in both **32,768-byte** cohorts. Absolute source byte perplexities are **10.96320** and **6.26811**, compared with **12.37514** and **9.85655** for the same-exposure count baseline. The source-prefix shams have unresolved effects on both contexts. [Independent confirmation](../../scripts/replay_inputs/joint_source_geometry/fresh/RESULT.md)

A matched chronological recurrence passes neither the joint mean-plus-shuffled advancement rule nor a seed-sensitive robustness test in the six opened panels. At **1,048,576 target bytes per fit**, mean NLL saved versus shuffled lags ranges from **0.00108 to 0.00199 nats/byte**. All 18 seed-and-document sensitivity intervals contain zero, including the prefix-gradient control. [Ordered-state contrasts and Lean](../../scripts/replay_inputs/joint_source_geometry/ordered/RESULT.md)

A matched **11.43M-parameter subword pilot** uses 2,097,152 target exposures over 1,048,576 distinct positions. The query cache scores **1.96645, 2.41390, and 1.69974 bits per UTF-8 byte** on host-held web, books and Federal Register. The source arm trails query by **0.00559, 0.00874, and 0.00257 nats/token** on average, with seed-aware intervals crossing zero. Fixed **512-example** LAMBADA, HellaSwag and ARC-Easy subsets yield **10.22%, 25.52%, and 26.37%** for the source arm and **10.29%, 25.26%, and 26.95%** for query. HellaSwag and ARC-Easy use character-normalized likelihood ranking. [Matched subword pretraining, controls, and all benchmark scores](../../scripts/replay_inputs/subword_source_geometry/RESULT.md)

The frozen **SmolLM2-135M** comparison uses the same scored tokens across arms in each panel. Local, lexical, source-aware, fixed-dose oracle and full-context perplexity on 65,536 host-held FineWeb-Edu tokens are **15.624, 15.381, 15.373, 14.908 and 13.675**. The complete table includes 98,304 book and 98,304 Federal Register tokens. Historical confidence misses the 0.002 nats/token advancement margin against lexical and matched query readers in all three panels. [Perplexity, paired intervals and split checks](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/frozen_pretrained_source_utility/RESULT.md).

With fixed lexical addresses, the frozen **SmolLM2-135M contextual value write** reports cropped, adaptive copy, contextual state, and full-context perplexity of **16.264, 15.948, 16.259, 14.180** on 65,536 tokens from 512 fresh web hosts, and **11.998, 10.946, 11.988, 8.452** on 65,536 tokens from eight newer Federal Register issues. Neither contextual head passes the fresh-host advancement rule. [Comparators, intervals, interventions, and Lean proof](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/contextual_value_write/RESULT.md).

An opened full-context teacher diagnostic uses the same per-token maximum loss increase of 0.15 nats for every output. A vocabulary-wide KL projection lowers loss relative to the uniform mixture by **0.03379** nats/token on web validation and **0.04075** on the earlier Federal Register sample. It has access to the whole causal context. [Opened comparison and proof](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/contextual_value_write/floor_write/RESULT.md).

The frozen SmolLM2 **learned state projection** reports cropped, adaptive copy, ordered state, and full-context perplexity of **17.033, 16.709, 17.027, 14.788** on 65,536 tokens from 512 fresh web hosts and **12.604, 11.361, 12.601, 8.624** on 65,536 tokens from eight October–November 2026 Federal Register issues. On the same 512-item classic subsets, ordered state scores **44.53%** LAMBADA final-word exact, **40.23%** HellaSwag normalized accuracy and **57.36%** ARC-Easy normalized accuracy. Cropped SmolLM2 scores **45.12%**, **40.23%**, and **57.42%**, respectively. [All arms, benchmark denominators and paired likelihood](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/learned_projection/RESULT.md).

On the same opened panels, exact output-KL training saves **0.00039** and **0.00186 nats/token** for the ordered head relative to state squared-error training. Adaptive copy retains lower loss on both domains. [Opened objective comparison](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/learned_projection/output_objective/RESULT.md).

The **complementary geometric and lexical cache** lowers adaptive-lexical perplexity from **15.870 to 15.619** on 65,536 tokens from 512 fresh web hosts and from **11.065 to 10.485** on 65,536 tokens from eight fresh Federal Register issues. On matched 512-item classic subsets, learned dot fusion reaches **46.22%** LAMBADA final-word exact (**7.461** PPL), **40.43%** HellaSwag normalized accuracy, and **57.16%** ARC-Easy normalized accuracy. The corresponding adaptive lexical scores are **45.12%** (**8.172** PPL), **40.56%**, and **57.29%**. [Full metrics and causal ablations](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/complementary_fusion/RESULT.md).

On **16,384 matched regulatory targets**, frozen complementary fusion gives perplexity **10.546, 9.961, and 9.615** at **1K, 4K, and 8K**, versus **11.054, 10.549, and 10.282** for adaptive lexical and **8.722, 7.487, and 7.042** for full context. The three horizons share the target IDs and the cropped decoder's exact scored probabilities. The documents were already used in the earlier transfer. [Matched length sweep, coverage, and probability proof](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/complementary_fusion/horizon/RESULT.md).

On previously scored FineWeb-Edu, books and Federal Register text, jointly trained wider lexical memory has perplexity of **642.79, 868.82 and 309.64**. Matched dot has **652.16, 874.06 and 320.74**. SiLU and product also trail wider lexical in all three means. Each of the three paired seeds has 1,048,576 supervised targets per arm. Source-and-seed intervals for dot versus wider lexical exclude zero on web and regulatory text and cross zero on books. [Full diagnostics and formal rank example](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/joint_token_memory/RESULT.md).

On **65,536 fresh book targets** and **65,536 fresh Federal Register targets**, the source-disjoint comparison gives wider lexical perplexity of **757.52 and 361.57**, dot **759.50 and 371.51**, SiLU **757.30 and 372.89**, product **757.05 and 371.93**, matched dense 256 **1,128.52 and 1,833.09**, and dense 1,023 **1,119.76 and 1,863.09**. The target exposure and initial decoder are matched. Dot beats dense short in both domains but misses the registered margin versus wider lexical in both. [Full fresh-source scorecard, source groups and interventions](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/joint_token_memory/transfer/RESULT.md).

A separate **65,536-book-target** and **65,536-regulatory-target** transfer tests direct address supervision. Correct-label PPL is **697.04 and 361.23**, compared with NLL-only dot **720.82 and 365.70**, shifted-label sham **703.63 and 363.28**, and wider lexical **711.65 and 354.38**. The trained objective passes paired recovery and loss gates versus dot and sham. The book loss gain over the sham is unresolved when resampling both seeds and sources. [Scores, intervals, causal ablations and exact replay](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/joint_token_memory/address_credit/RESULT.md).

On two opened **98,304-target** panels, training on the shortlist boundary scores **874.89** PPL on books and **323.37** on regulations. Full-pool address labels score **845.15** and **316.06** on the same targets. Eligible recovery falls by **3.48** and **4.05** percentage points relative to full-pool labels. The shifted rank-loss control scores **869.26** and **322.39**. [See the frozen checkpoints, three paired seeds, and component breakdown](../../scripts/replay_inputs/joint_token_memory/address_credit/write-ceilings/RESULT.md).

On the larger six-arm run, all models see **8,388,608 training targets**. Correct-label memory scores **307.86, 390.33, and 196.59** PPL on held FineWeb-Edu and opened books and regulations. Dot scores **319.06, 412.61, and 202.69**. Wider lexical scores **322.91, 409.86, and 204.59**. Dense 256 scores **559.71, 628.20, and 1,050.25** and dense 1,023 scores **577.00, 649.62, and 1,090.96**. Native likelihood improves by **0.03574 [0.01464, 0.07176]** nats/token, and eligible recovery by **7.47** points versus dot. [Matched PPL, compute views and component replay](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/RESULT.md).

A separate frozen replay of **196,608** already scored FineWeb-Edu targets allocates the correct-label gain over NLL-only dot of **+0.03574 [0.01471, 0.07198]** nats/token to the base and lexical path (**+0.03445**), gate (**−0.00037**), and actual selected vote (**+0.00166**, interval includes zero). The gate allocation is **+0.00521** on the **87,792** eligible lexical misses and **−0.00488** on the complement. [Matched trajectory and uncertainty](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/gate-address/RESULT.md)

On the same frozen **GAO and USGS** sets with **24,576 targets per genre and three paired seeds**, an eight-group prefix gate improves a global gate by **0.00300 nats/token** in each genre for the correct-label arm. It raises NLL versus the actual trained gate by **0.01305 [0.01153, 0.01448]** on GAO and **0.01537 [0.01314, 0.01752]** on USGS. No arm passes its paired advancement rule. [Results and checked mixture calculation](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/prefix-gate/RESULT.md)

On **3,702 eligible positions from 64 previously opened web hosts**, **79.55%** have multiple correct earlier occurrences. At the final correct-label fit the highest-scoring occurrence receives **30.72%** of the correct-token training share, compared with **17.41%** for NLL-only dot. Equalizing the gradient across occurrences preserves the auxiliary forward loss and token-level gradient sums, and removes **12.59% [11.75, 13.43]** of the original squared score-gradient norm under correct labels. This is a frozen learning-mechanism comparison. [Paired diagnostic and verified projection identity](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/occurrence-credit/RESULT.md)

On **4,096 recipient targets per seed**, a fixed-parameter-norm replay at the final correct-label checkpoint changes loss by **+0.10461** nats/token for the original address gradient and **+0.09682** for equal-share credit at norm 0.10. The equal-share gain over original is **+0.00779 [−0.02547, 0.04953]**. Both directions also raise loss when the memory branches are bypassed. [Same-norm replay and verified response bound](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/occurrence-interference/RESULT.md)

At **8.39M training targets** and on **196,608 held next tokens**, equal-share occurrence credit changes likelihood by **−0.00151 [−0.02408, 0.02006]** and **+0.00077 [−0.01134, 0.01061] nats/token** versus the original direction at original and smaller score-gradient norms. Both miss the registered direction criterion. Eligible retrieval also remains unresolved, at **−0.14** and **−0.11** points. The original correct-label model achieves **307.86 PPL / 39.02% eligible recovery** versus **319.06 / 31.56%** for ordinary dot training. [Matched training and gradients](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/occurrence-credit/matched-fit/RESULT.md).

On **262,144 new FineWeb-Edu targets** after **12,582,912 training targets**, correct address labels score **261.88 and 250.33** PPL at widths 192 and 288, versus **278.07 and 261.61** for matched dot. Eligible recovery gains are **+8.55 and +8.24 points**. Both widths pass the registered host-paired criteria against dot and shifted labels. With seeds also resampled, the width-288 NLL gain against dot is **+0.04409 [−0.00110, 0.08387]** nats/token. [All six arms, learning curves, and fixed optimizer-time comparisons](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/RESULT.md)

On **18,432 tokens each** from held Rust and Go documentation, correct address labels clear both prespecified matched controls at both widths. Rust perplexities at widths 192 and 288 are **121.74 and 118.51** versus dot **128.21 and 123.75**. Go perplexities are **216.93 and 211.14** versus dot **231.66 and 224.89**. Correct-token recovery gains are **+6.85 and +6.72 points** on Rust (5,090 eligible targets) and **+7.93 and +8.16 points** on Go (5,814 eligible). The frozen geometric-read increment over matched dot is positive across all four joint paired intervals. Just 98 Go prefixes are exactly novel relative to the older snapshot. [Technical transfer results and protocol](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/manuals/RESULT.md).

[Five-source comparison table](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/across-sources/RESULT.md) aligns next-token loss, eligible recovery and the direct read increment for both decoder widths. It marks previously opened sources and reports each target denominator.

On held **Transport research reports from 2022 and 2026** with **8,192 targets per cohort**, the original correct-label objective clears both prespecified likelihood and retrieval comparisons at both widths. Gains over ordinary dot range from **0.04589 to 0.06007 nats/token** and **6.29 to 7.91 eligible-recovery points**. The isolated geometric read is less consistent. [Chronological held results](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/transport/RESULT.md).

Frozen **SmolLM2-135M address isolation** adds **4.70–4.81** eligible-recovery points on 65,536 FineWeb-Edu targets and **6.83–7.82** points on 8,192 Environment targets over geometry-matched ordinary NLL when trained with correct address labels. Neither geometry clears the held likelihood criterion. Correct-label cosine/product perplexity is **16.7447/16.7426** on web and **13.0911/13.0990** on Environment. Wide lexical scores **16.7212/12.9650** and frozen full context scores **15.0181/10.5788**. [All arms and uncertainty](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/frozen-smollm2/RESULT.md).

The **support-preserving SmolLM2 receiver** has perplexity **16.7972** on 65,536 targets from 512 new web hosts and **22.5226** on 12,288 targets from 12 Energy reports. At matched validation probability movement, global reallocation scores **16.7441/22.4365** and wide lexical scores **16.7357/22.3264**. Support preservation eliminates the cost on shortlist misses while losing more on hits. [Read comparison and finite-support proofs](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/support-preserving/RESULT.md).

The **two-part frozen SmolLM2 receiver** passes the registered held transfer test. On 65,536 fresh web tokens and 12,288 Work and Pensions tokens, combined perplexity is **16.2974/14.3366**, matched global **16.4227/14.8310**, wide lexical **16.4261/14.5532**, and full context **14.6159/11.0688**. The shortlist is unchanged. [Held probabilities and component gains](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/factorized-receiver/RESULT.md).

The **jointly continued two-part receiver** passes the registered loss comparison at widths 192 and 288 on 65,536 new web targets and 12,288 UK Energy targets. Its perplexities are **270.54/253.16** on web and **276.70/261.48** on Energy. The matched mixture scores **272.41/254.98** and **280.25/265.49** respectively. The shortlist-membership loss explains most of the gain, while eligible recovery falls by 0.20–0.58 percentage points. [All four paired intervals, controls and readout swaps](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/joint-factorized-receiver/RESULT.md).

On **49,152 archived validation targets**, frozen **SmolLM2-1.7B** has perplexity **9.7116** with the factorized readout, **9.7067** with the matched mixture and **9.7073** with lexical alone. Untouched short/full perplexity is **9.7227/8.6015**. The factorized receiver misses the archived feasibility rule at three paired seeds. The same untouched base scores **69.92%/69.73% LAMBADA exact**, **51.37%/51.17% HellaSwag summed**, and **77.73%/77.93% ARC-Easy summed** on the retokenized 512-item panels in short/full order. [Archived losses and classic counts](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md).

The **SmolLM2-1.7B final-state continuation** misses the registered held test. On 65,536 FineWeb-Edu and 12,288 GAO targets, factorized perplexity is **9.7470/7.9451**, matched mixture **9.7462/7.9432**, lexical only **9.6854/7.8979**, untouched short **9.7038/8.0534**, and full context **8.6241/6.2778**. Factorized eligible recovery is **28.07%/31.73%**, versus **28.44%/32.01%** for mixture. [Held intervals and adapter geometry](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#fresh-final-state-continuation).

On the fixed **512-item** classic panels, the final SmolLM2-1.7B factorized and matched mixture arms score **70.12%/70.12% LAMBADA exact**, **50.91%/50.85% HellaSwag summed**, and **77.02%/76.89% ARC-Easy summed**. All primary paired intervals versus the untouched short-context model include zero. [Adapted scores, untouched reference, and paired intervals](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#adapted-classic-capability).

On **16,384 archived SmolLM2-1.7B targets from 113 hosts**, the rank-32 weighted oracle projection recovers **15.93%** of the full-context loss gap, versus **8.20%** for ordinary PCA. Its causal blocked-history predictor misses the predeclared criterion. At quarter strength it gains **0.000182 [−0.000483, +0.000835]** nats/token versus untouched short context. At full strength it loses **0.003609**. [Oracle compression and causal prediction](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#compressing-the-exact-longer-context-residual).

The **archived order intervention** on the same **16,384 targets** finds neither tagged sub-blocks nor tagged tokens improves next-token loss over the two pooled controls at both fixed doses. At quarter strength their gains over untouched are **+0.000072 [−0.000641, +0.000831]** and **−0.000049 [−0.000651, +0.000572]** nats/token. Both react to reversal, with **5.7%** and **4.0%** of the teacher’s weighted change magnitude and unresolved directional alignment. [Order intervention and Lean verification](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#what-happened-when-the-reader-could-see-order).

On the same **16,384 archived targets**, the **paired teacher objective** gains **+0.000489 [−0.000137, +0.001108]** nats/token over untouched short context at quarter strength and loses **0.002619** at full strength. Its directional gain on **9,431** responsive positions with an unseen edit is unresolved against both controls. [Paired teacher objective, intervals, and formal decomposition](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-a-paired-teacher-objective-learn-the-direction).

On **6,144 held NASA OIG targets from 12 reports**, **untouched short/full NLL** is **2.059906/1.832862** nats/token. The paired reader at quarter strength is **2.059245**, a gain of **+0.000661 [−0.000723, +0.001880]** over untouched short. Full context beats a different-report prefix by **+0.211664**. The paired reader's corresponding gain is **−0.000488 [−0.001329, +0.000334]**, so the frozen fit misses the transfer rule. [Independent report scores and provenance](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-the-frozen-reader-use-history-on-independent-reports).

On the **same 6,144 previously scored NASA positions**, restoring **one/two** blocks into the wrong prefix recovers **22.3%/41.1%** of native intact-context gain for uniform choice and **37.4%/60.7%** for overlap with visible recent tokens. The fixed most recent block gives **37.9%**. These are controlled interventions with an unchanged short input. [Budgets, matched intervention effects, and oracle analysis](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#how-much-history-helps-when-only-one-or-two-blocks-are-restored).

On those **same 6,144 tokens**, a causal **full-information feedback** selector recovers **50.5%/71.0%** of native gain at one/two blocks. Fixed recency recovers **37.9%/65.7%**. The one-block advantage is **+0.02677 [+0.00816, +0.04423]** nats/token. At two blocks it is **+0.01125 [−0.00594, +0.02813]**. The selector uses previous-token losses for all restoration actions. [Replay and recurrence](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#can-earlier-prediction-feedback-replace-static-block-selection).

On the **same NASA replay**, reducing feedback to one observed block gives **−0.01827 [−0.04149, −0.00233]** nats/token versus fixed recency without exploration, and **−0.02057 [−0.03751, −0.00857]** with 10% exploration. One extra probe gives **−0.00892 [−0.02818, +0.01034]**. The six-observation advantage remains in the parity check. [Matched observation budgets and formal checks](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-the-selection-gain-survive-with-fewer-feedback-observations).

On **12,288 held House committee report positions from 24 documents**, **all-candidate feedback** and **one extra probe** improve over fixed one-block recency by **+0.06464 [+0.04049, +0.09041]** and **+0.03325 [+0.01030, +0.05518]** nats/token. Both one-observation intervals cross zero. The one-probe comparison against visible token overlap is unresolved. Native intact short/full NLL is **1.81407/1.57881**. [Independent transfer and source lock](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#which-feedback-budgets-transfer-to-house-committee-reports).

On the **previously scored NASA tape**, a **same-token reference at two observations** gains **+0.01325 [+0.00061, +0.02340]** over recency and **+0.02105 [+0.01013, +0.02810]** over using the previous token’s reference loss. [Reference timing comparison](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-matching-the-two-losses-on-the-same-token-help).

On the **12,288 held House report tokens**, the same-token anchor improves on fixed recency by **+0.03638 [+0.01958, +0.05486]** nats/token and the delayed anchor by **+0.02772 [+0.01473, +0.04062]**. Intervals overlap zero against visible overlap and the cycling probe. [Frozen cross-collection replication](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-the-same-token-comparison-replicate-on-house-reports).

In a **512-token cached House commissioning trace**, the matched feedback rule agrees with the BF16 dense reference on **79.5%** of actions, below the **95%** screen. The implementation takes **9.38 s** versus **4.60 s** for cached fixed recency on the same four windows. [Native cache work and parity](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#cached-streaming-fidelity-and-cost).

In the **256-token precision diagnosis**, cached and dense choices agree on **74.6%** in default BF16, **80.5%** in forced-math BF16, and **100%** in forced-math FP32. The FP32 dense reference itself agrees with default BF16 dense on **76.2%** of decisions. [Within-regime precision audit](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#does-common-precision-restore-cached-routing-fidelity).

The **matched contextual key/value factorial** is an archived test on **16,384 targets**. Static/static, contextual/static, static/contextual, and contextual/contextual gains against untouched short are **−0.000049**, **+0.000133**, **−0.000458**, and **−0.000443** nats/token at quarter strength. The four intervals cross zero. [Factorial and separate key/value replacements](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/stronger-factorized-receiver/RESULT.md#do-contextual-keys-or-contextual-values-improve-the-read).

On a common mix of lexical hits, occurrence counts and frozen dot-body probability bands, the geometric-read advantage over dot exceeds the FineWeb-Edu advantage by **0.03048 and 0.03330 nats/token** on Rust and **0.03620 and 0.03162** on Go at widths 192 and 288. All four intervals are above zero. The geometric-to-lexical target probability ratio accounts for **87–94%** of the standardized point differences. [Source replay and Lean proof](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/source-read/RESULT.md).

On repeated-occurrence lexical misses, a matched vote replay finds that changed hits exceed the shared-hit contribution to the technical-source gain by **0.09406 and 0.08953 nats/token** on Rust and **0.13270 and 0.13173** on Go. All four paired intervals are positive. The net changed-hit effects already subtract the harm on targets that only dot retrieves. [Address-versus-vote replay](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/value-read/RESULT.md).

On **18,432 targets each** from independently held NumPy and PostgreSQL manuals, norm-matched utility weighting misses both registered likelihood comparisons per project. Relative to original correct-label training, its NLL gains are **−0.01006** on NumPy and **−0.01577** on PostgreSQL, with eligible recovery lower by **1.35 and 3.20 points**. [Matched utility-training scorecard](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/utility-training/RESULT.md).

At **12.58M training targets per model**, the three fixed **512-item** capability subsets give correct labels versus dot **5.14% vs 6.71%** and **9.90% vs 7.10%** for LAMBADA exact at widths 192 and 288. The wider paired gain is **+2.80 [0.33, 5.66] points** over dot and **+1.43 [−0.72, 3.71]** over shifted labels. HellaSwag summed scores are **25.78% vs 25.59%** and **25.59% vs 26.30%**. ARC-Easy summed scores are **29.88% vs 29.95%** and **29.30% vs 29.23%**. Each HellaSwag and ARC-Easy paired interval over dot crosses zero under both choice rules. [Complete classic capability results](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/capacity/classic/RESULT.md).

Three classic capability checks use the same final checkpoints with **512 items per task**. Correct address labels score **6.38%** LAMBADA exact, **25.46%** HellaSwag summed, and **29.82%** ARC-Easy summed. Matched dot scores **7.10%, 25.26%, and 30.21%**. Paired accuracy intervals all span zero. Character-normalized HellaSwag and ARC-Easy scores are **24.15% and 25.78%** for correct labels, **24.67% and 26.11%** for dot. [Full table, audit limits, and item-level replay](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/classic/RESULT.md).

On **24,576 new targets per genre** from **8 GAO and 8 USGS reports**, correct labels score **229.16 and 244.44** PPL. Dot scores **234.15 and 258.21**, shifted labels **240.26 and 263.45**, and wider lexical **242.78 and 263.37**. Correct labels improve eligible recovery versus dot by **7.50** and **6.95** points. GAO versus dot clears the paired document criterion and includes zero with document-and-seed resampling. [All six controls, source roster, and exact replay](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/transfer/RESULT.md).

On **12,288 targets per project** from fresh CPython and Julia manuals, correct labels score **139.82 and 203.86** PPL. Dot scores **144.52 and 206.77**, shifted labels **144.27 and 206.98**, and wider lexical **140.93 and 207.57**. All four primary document-level comparisons pass and the two Julia likelihood intervals span zero with document-and-seed resampling. Neither training-path effect clears its two-project replication rule. [Full nine-arm and versioned-manual analysis](../../scripts/replay_inputs/joint_token_memory/address_credit/scale/gradient-routes/manuals/RESULT.md).









### From-scratch TinyStories byte prediction

On **1,024 held stories** from the historical split, three paired fits at **4,194,304 next-byte targets** per model give **3.2020 bits/byte** for widened dot, **3.2156** for identity KAM, **3.2158** for norm-preserving SiLU KAM, and **2.0831** for GRU. The primary SiLU-minus-identity contrast is **+0.000154 [−0.000435, +0.000743] nats/byte**. The GRU's advantage accompanies a much faster decay of sensitivity to a replaced prefix. [Protocol, paired outcomes, interventions and figure](../../scripts/replay_inputs/tinystories_score_map_pretraining/RESULT.md)

Using the same TinyStories bytes, a **three-byte count predictor** reaches **1.27656 nats/byte**, ahead of the GRU at **1.44386**, and the validation-selected seven-byte predictor reaches **0.93024**. Restricting the frozen GRU to eight recent bytes changes its final-64-target loss by **+0.00772 nats/byte** with a seed range of **+0.00443 to +0.00952**. The count method uses a different storage and compute budget. [Exact-context intervention, checkpoint trajectories and aggregate scores](../../scripts/replay_inputs/tinystories_local_context/RESULT.md)

On **210 matched LAMBADA lexical-cue passages**, the frozen TinyStories fits at 1,024 updates give whole-window two-choice accuracy of **46.67%** (dot), **47.62%** (identity KAM), **47.30%** (SiLU KAM), and **54.92%** (GRU). No architecture clears the full-versus-local competence or distance-matched cue gate. This is a byte-level transfer subset and a separate protocol from the full publisher-token Llama evaluation. [Fixed local control and cue/sham interventions](../../scripts/replay_inputs/lambada_byte_cue_transfer/RESULT.md)

### Verified opposite-answer table lookup

On disjoint field combinations at width 64, per-world accuracy is **49.67–50.30%** across the six matched small-model arms. Contextual Q/K SiLU changes both-correct versus identity KAM by **−1.07 [−46.09, +43.94] points**. Both-wrong rates rise alongside both-correct rates. At the longer width, contextual Q/K achieves **5.44% both correct and 5.44% both wrong**. [Learning curves, matched target edits and formal paired accounting](../../scripts/replay_inputs/paired_table_retrieval/RESULT.md)

With a typed record parser and address supervision, additive dot, SiLU, and product scoring all reach **100%** first-row lookup and paired accuracy on the four- and nine-record held panels in each of three fits. Without address supervision, the same score families reach **99.77–100%** paired checkerboard accuracy with only **33.33%** correct first-row selection averaged across seeds. In two seeds the models read and reverse a one-field neighbor. [Exhaustive label intervention and verified routing/readout accounting](../../scripts/replay_inputs/record_retrieval/RESULT.md)

With the same typed parser and only answer loss, **12.5% uniform-label anchors** and **100% independent training labels** both recover **100%** correct first-row and paired-answer behavior on the held four- and nine-record panels in all nine score-by-seed fits. A **12.5% independent replacement** recovers exact lookup in **five of nine** fits. [Matched payload distributions, trajectory, and signed reader diagnosis](../../scripts/replay_inputs/label_distribution_retrieval/RESULT.md)

Across **54 raw-token lookup fits** with the same payload intervention, held 64-token checkerboard accuracy stays at **49.67–50.30%** per world. Position-supervised heads put **99.5–99.8%** of final-layer attention on the four value tokens by update 64 and select the correct one about **25%** of the time. With independent labels, forcing the correct value read yields **100%** paired accuracy versus **33.30%** for the matched wrong read. [Matched results, head maps and Lean check](../../scripts/replay_inputs/raw_label_support/RESULT.md)

An equal-parameter **adjacent-token mixer** lifts supervised raw-dot lookup from **24.96% to 99.73%** exact retrieval and **30.19% to 99.97%** both-correct versus distant taps. Both KAM variants recover nearly exact paired answers under the same correction. A separate generated layout confirms the gain. Removing the learned contribution at the correct value yields **22.82%** both-correct versus **99.20%** when removed at the matched wrong value. [Held curves, record-move geometry and read-path interventions](../../scripts/replay_inputs/local_token_binding/RESULT.md)

On a separate 64-token layout draw, the frozen adjacent-dot model answers **99.92%** of both-world pairs in the original format, **17.85%** after reversing record fields only, **92.20%** after reversing records and query together, and **26.32%** after inserting one gap. Forcing the correct value retains **100%** in every format. [Same-table format interventions](../../scripts/replay_inputs/local_token_binding/LAYOUT_RESULT.md)

In **36 raw-token variable-gap fits**, a supervised recurrent front end raises exact retrieval on older record fields outside the trained gap range from **21.51% to 79.52%**, **+58.02 [44.50, 71.54]** points relative to the six-token mixer. Both-answer accuracy rises from **33.25% to 86.05%**. Records, answers, and evaluation width stay fixed. [Learning curves, state traces and necessity/sufficiency interventions](../../scripts/replay_inputs/variable_gap_binding/RESULT.md)

### From-scratch WikiText byte prediction

Across **27 fits** with **16.78M targets each**, a recurrent widened-dot front gives **2.5859 bits/byte** versus **2.6297** with the 16-lag input bottleneck and **2.5813** with the full-width six-lag mixer. The five-byte count reference gives **1.9595 bits/byte**. Recomputing the recurrent contribution from the last 16 bytes changes held loss by **−0.000018 [−0.000116,+0.000080] nats/byte** on the diagnostic sample. The test contains 1.27 million held byte targets across 61 articles. [Fixed native comparison and cue edits](../../scripts/replay_inputs/wiki_recurrent_byte_pretraining/RESULT.md)

### WikiText cue-weighted byte prediction

Across **54 matched fits** and **996 fresh repeated-word targets from 128 articles**, the widened-dot GRU trained with the cue visible lowers clean target-word loss by **0.02145 [0.01561, 0.02730] nats per target byte** relative to the cue-erased objective. The recurrent advantage beyond the six-byte front is **+0.00468 [−0.00133, +0.01069]** and misses the seed interval gate. The GRU state swap at the target changes loss by about one millionth of a nat per byte. Ordinary held loss rises **+0.09598 [0.07934, 0.11262]** versus the zero-weight control. On the same lexical cohort a prefix-only word cache scores **0.73262** clean and **1.55766** when the older word is removed. [Matched objectives, figure, intervals, and receipts](../../scripts/replay_inputs/wiki_auxiliary_cue_learning/RESULT.md)

In a frozen replay on the same cohort, the GRU’s relative state displacement fell to **0.00000213** at 24 bytes from the edited source. The two-path cue attribution assigned **17.366** millinats per target byte to raw embeddings and **9.990** to front-end features. Restoring only later features changed the cue loss by **−0.138** millinats per byte. [Full-state traces and matched causal replay](../../scripts/replay_inputs/wiki_auxiliary_cue_learning/state_geometry/RESULT.md)

On **262,144 ordinary bytes from 128 further WikiText articles**, prefix-calibrated word memory improves five-byte counts from **1.35876** to **1.35303 nats/byte**, a gain of **0.00573 [0.00466, 0.00683]**. Rotating the proposed letters with gate weights fixed gives **1.37317**. This is a separate calibrated count-reference experiment. [Matched all-byte results and Lean bounds](../../scripts/replay_inputs/wiki_auxiliary_cue_learning/ordinary_cache/RESULT.md)

Replaying the same ordinary-byte panel on frozen models, the count-trained gate improves the final six-byte widened dot from **1.78262** to **1.76893 nats/byte**, a mean gain of **0.01370 [0.01338, 0.01401]** across three seeds. Identity KAM and SiLU KAM gain **0.01395** and **0.01381** in the same front. The gate and neural scoring weights are fixed during held evaluation. [Frozen transfer and rotated-memory control](../../scripts/replay_inputs/wiki_auxiliary_cue_learning/neural_cache/RESULT.md)

With joint training on the same 16.78M byte labels and a further 128-component WikiText holdout, widened dot with the real cache reaches **1.76940 nats/byte**, compared with **1.78563** for ordinary training and **1.77093** when the ordinary model is given the fixed count gate. Joint training gives **+0.02829 [0.00853, 0.04806]** of gain against the fixed gate at 64 updates and **+0.00153 [−0.00464, +0.00769]** at the registered final age. [Three score maps, sealed source and full trajectories](../../scripts/replay_inputs/wiki_auxiliary_cue_learning/joint_fit/RESULT.md)

## Matched Llama 3 benchmark results

KAM and dot use the same frozen Llama 3 8B Instruct backbone, the same three fit seeds and the same parameter count. All fitted cells here use learning rate 0.00008 and KL weight 0.5. The untouched column evaluates the shared base with the same scoring protocol in each row. [Checkpoint selection and identities](MATH_KL_TRANSFER.md)

| Benchmark | Metric | Untouched Llama | KAM | Dot | Items |
|---|---|---:|---:|---:|---:|
| [HumanEval](#intermediate-kl-at-the-lower-learning-rate) | Pass@1 ↑ | 47.56% | 52.03% | 50.00% | 164 |
| [MBPP](#intermediate-kl-at-the-lower-learning-rate) | Pass@1 ↑ | 49.20% | 48.33% | 48.93% | 500 |
| [GPQA Diamond](#intermediate-kl-at-the-lower-learning-rate) | Accuracy ↑ | 29.80% | 27.95% | 30.81% | 198 |
| [MMLU](#intermediate-kl-at-the-lower-learning-rate) | Accuracy ↑ | 61.19% | 61.40% | 60.57% | 14,042 |
| [GSM8K](#intermediate-kl-at-the-lower-learning-rate) | Marked exact match ↑ | 62.55% | 73.36% | 71.49% | 1,319 |
| [MMLU, equal subject weighting](MMLU_DOMAIN_REGROUPING.md#paired-results-by-subject-weighting) | Accuracy ↑ | 61.71% | 62.22% | 61.52% | 14,042 |
| [MATH-500](FULL_MATH500.md#results) | Shared mathematical equivalence ↑ | 29.40% | 27.67% | 28.13% | 500 |
| [DROP scalar subset](../../scripts/replay_inputs/drop_scalar_benchmark/README.md#published-scores) | Raw-continuation official EM / F1 ↑ | 0.00% / 7.34 | 0.26% / 9.21 | 0.26% / 10.62 | 256 |
| [DROP number-only fresh](../../scripts/replay_inputs/drop_format_prompt_budget/README.md) | Number-only official EM / F1 ↑ | 49.22% / 58.52 | 48.70% / 59.22 | 47.92% / 57.27 | 128 |
| [ROPES official development](../../scripts/replay_inputs/ropes_standard_development/README.md) | Author EM / word F1 ↑ | 34.95% / 49.22 | 54.78% / 66.45 | 46.54% / 59.19 | 1,688 |
| [ROPES author contrasts, original](#ropes-author-contrast-pairs) | Author EM / word F1 ↑ | 15.30% / 34.37 | 21.42% / 39.58 | 20.26% / 38.96 | 974 |
| [ROPES author contrasts, edited](#ropes-author-contrast-pairs) | Author EM / word F1 ↑ | 12.32% / 26.49 | 16.19% / 29.96 | 15.09% / 29.26 | 974 |
| [ROPES author contrasts, both versions](#ropes-author-contrast-pairs) | Both exactly correct ↑ | 3.80% | 6.67% | 6.33% | 974 pairs |
| [QuaRTz official development](../../scripts/replay_inputs/quartz_matched_development/README.md) | Author choice accuracy, supplied rule ↑ | 82.03% | 79.95% | 75.78% | 384 |
| [WikiText-103](WIKITEXT_FULL_PERPLEXITY.md#full-publisher-test-results) | 8K token perplexity ↓ | 7.201 | 6.569 | 6.491 | 289,075 |
| [WikiText-103, article resets](WIKITEXT_PERPLEXITY_GEOMETRY.md#matched-8k-results) | 8K token perplexity ↓ | 7.289 | 6.671 | 6.523 | 289,014 |
| [GovReport](GOVREPORT_PERPLEXITY.md#complete-200-report-results) | 8K token perplexity ↓ | 6.859 | 6.101 | 6.140 | 2,047,873 |
| [SciFact](SCIFACT_VERIFICATION.md#full-corpus-and-frozen-reader-results) | Three-way macro F1 ↑ | 50.15 | 49.62 | 49.81 | 300 |
| [TabFact Test-small](../../scripts/replay_inputs/tabfact_standard_benchmark/README.md#matched-model-result) | Two-order pooled accuracy, historical denominator ↑ | 58.54% | 62.63% | 63.29% | 1,997 |
| [ANLI R3](ANLI_ADVERSARIAL_INFERENCE.md#complete-matched-test-results) | Pooled accuracy ↑ | 46.67% | 46.81% | 46.53% | 1,200 |
| [ANLI R3](ANLI_ADVERSARIAL_INFERENCE.md#calibration-on-disjoint-development-premises) | Three-choice NLL, development-calibrated ↓ | 1.030 | 1.031 | 1.034 | 1,200 |
| [HellaSwag](HELLASWAG_MATCHED.md#full-validation-scores) | Character-normalized accuracy ↑ | 75.81% | 77.00% | 77.83% | 10,042 |
| [PIQA author validation](../../scripts/replay_inputs/piqa_matched_development/README.md) | Character-normalized continuation accuracy ↑ | 78.67% | 79.27% | 79.13% | 1,838 |
| [Social IQa author validation](../../scripts/replay_inputs/social_iqa_matched_development/README.md) | Raw continuation accuracy ↑ | 48.62% | 48.60% | 47.73% | 1,954 |
| [DREAM author development](../../scripts/replay_inputs/dream_matched_development/README.md) | Original-order continuation accuracy ↑ | 75.39% | 76.55% | 75.65% | 2,040 |
| [BoolQ author development](../../scripts/replay_inputs/boolq_matched_development/README.md) | Yes/no accuracy ↑ | 81.13% | 81.21% | 81.44% | 3,270 |
| [TimeDial author challenge](../../scripts/replay_inputs/timedial_matched/README.md) | Exact top-two accuracy ↑ | 69.66% | 69.44% | 65.01% | 1,104 |
| [TimeDial four balanced orders](../../scripts/replay_inputs/timedial_balanced_layouts/README.md) | Four-layout pooled exact top-two accuracy ↑ | 77.99% | 79.35% | 78.59% | 1,104 |
| [QuAIL author development](../../scripts/replay_inputs/quail_matched_development/README.md) | Original-order choice accuracy ↑ | 73.66% | 73.77% | 73.81% | 2,164 |
| [QuAIL author development](../../scripts/replay_inputs/quail_matched_development/README.md) | Original-order four-choice NLL ↓ | 0.8891 | 0.7989 | 0.7701 | 2,164 |
| [WinoGrande official validation](../../scripts/replay_inputs/winogrande_continuation/README.md) | Suffix continuation accuracy ↑ | 72.14% | 72.32% | 72.17% | 1,267 |
| [WinoGrande official validation](../../scripts/replay_inputs/winogrande_continuation/README.md) | Binary option NLL ↓ | 0.62305 | 0.57923 | 0.56996 | 1,267 |
| [LongBench v2](LONGBENCH_V2_MATCHED.md#complete-fixed-budget-results) | Four-order pooled 8K-capped accuracy ↑ | 32.21% | 30.35% | 30.75% | 503 |
| [LongBench v2, BM25 passages](LONGBENCH_V2_PASSAGE_SELECTION.md#equal-width-held-out-comparison) | Four-order pooled 8K-capped accuracy ↑ | 32.01% | 31.94% | 31.94% | 503 |
| [RULER MultiKey-3, 4K](../../scripts/replay_inputs/ruler_multikey3/README.md) | Official UUID recall ↑ | 100.00% | 100.00% | 100.00% | 128 |
| [RULER MultiKey-3, 8K](../../scripts/replay_inputs/ruler_multikey3/README.md) | Official UUID recall ↑ | 95.31% | 94.79% | 94.01% | 128 |
| [LAMBADA OpenAI](../../scripts/replay_inputs/lambada_context/README.md) | Final-word greedy accuracy, full context ↑ | 71.86% | 71.93% | 71.94% | 5,153 |
| [LAMBADA OpenAI](../../scripts/replay_inputs/lambada_context/README.md) | Word perplexity, full context ↓ | 3.105 | 3.274 | 3.302 | 5,153 |
| [LAMBADA OpenAI, last 32](../../scripts/replay_inputs/lambada_context/README.md) | Final-word accuracy with early keys masked ↑ | 31.36% | 31.55% | 31.25% | 5,153 |

The GSM8K marked score is sensitive to the answer format. On the same 128 fresh DROP passages, number-only wording lifts untouched exact match from zero to 49.22%. The 32-token and 96-token exact-match results coincide. RULER MultiKey-3 scores UUID retrieval inside a response and saturates at 4K. The 8K difference is **+0.78 [−0.78, +2.60]** points for KAM versus dot. The complete MATH-500 comparison and the SciFact joint outcome both have paired intervals spanning zero. Fixed-memory KAM has lower perplexity on GovReport, and dot has lower perplexity on WikiText-103. The opposite signs persisted after matching article boundaries and target stride on WikiText. [GSM8K prompt intervention](GSM8K_FORMAT_EFFECTS.md) · [NVIDIA MultiKey-3 score and format](../../scripts/replay_inputs/ruler_multikey3/README.md) · [Paired mathematical evaluation](FULL_MATH500.md#results) · [Scientific retrieval and stance](SCIFACT_VERIFICATION.md#full-corpus-and-frozen-reader-results)

### Native ROPES short answers

Across all **1,688** original author development questions, KAM exceeds dot by **+8.23 [0.44, 16.43] EM points** and **+7.27 [0.30, 13.94] word F1 points**. The paired 95% intervals resample 51 complete source components and the three checkpoint pairs. The smallest paired seed gain is **+0.24 EM / +0.56 F1** points. The 447-question exact-source-clean cohort is descriptive. This benchmark used the complete development split. [Metrics and reproducibility](../../scripts/replay_inputs/ropes_standard_development/README.md)

### ROPES author contrast pairs

On **974 publisher-selected pairs** with both original and edited prompts, the same frozen adapters give an edited EM gain of **+1.10 [−0.90, +3.11] points**. The corresponding original gain is **+1.16 [−1.64, +3.87]**. The KAM–dot gap changes by **−0.07 [−2.05, +2.00]** after the edits. The estimated retention passes the predefined −5-point bound, while the edited result misses the +5-point superiority criterion and is positive in two of three fits. The both-correct gap is **+0.34 [−1.04, +1.64]** points. The full-set comparison includes 820 pairs linked to exact project history. The remaining 154 give **−0.87 points** of edited EM descriptively. [Full paired scores and source scope](../../scripts/replay_inputs/ropes_authored_context_contrast/STANDARD_RESULT.md) · [Course figure](https://www.raulv.dev/KAM/evidence.html#ropes-author-contrasts)

### ROPES field visibility

Each score below is author exact match / word F1 on the same 1,688 development questions. Fitted arms average the three paired seeds.

| Visible fields | Untouched Llama | KAM | Dot |
| --- | ---: | ---: | ---: |
| Both | 34.95 / 49.22 | 54.78 / 66.45 | 46.54 / 59.19 |
| Situation only | 36.20 / 49.73 | 56.99 / 65.58 | 46.05 / 56.42 |
| Background only | 11.91 / 21.16 | 17.61 / 26.76 | 18.52 / 27.40 |
| Neither | 31.99 / 43.97 | 39.02 / 48.80 | 31.77 / 42.03 |

The prespecified F1 interaction is **+0.50 [−8.75, +7.38] points**, below the release gate. Situation visibility yields **+7.90 [2.06, 13.90]** F1 points as a secondary interaction. The question remains visible under every mask. All original full responses replay exactly. [All paired effects and source sensitivity](../../scripts/replay_inputs/ropes_context_visibility/README.md)

### Native LAMBADA evidence add-back

On **384** independently reserved author-development passages containing the target word earlier, full / last-32 / last-32-plus-target accuracy is **73.96% / 3.39% / 8.33%** for untouched Llama, **72.66% / 2.86% / 6.86%** for KAM, and **71.70% / 2.60% / 5.38%** for dot. Full word perplexity is **2.719 / 3.099 / 3.385** in that model order. The exact add-back recovers **23.39% [19.60%, 27.26%]** of untouched Llama's full-versus-local word log-loss benefit, with **0.18% [−0.61%, 0.97%]** for the matched sham. The cohort selects passages with a verified distant literal cue. [All four restrictions, three paired seeds and exact scorer receipts](../../scripts/replay_inputs/lambada_distal_key_addback/README.md)

On a fresh **256**-passage cohort, keep the earlier exact word and the same six-key budget. Replacing matched sham neighbors with its real neighbors raises accuracy from **16.41% to 65.63%** for untouched Llama, **15.89% to 64.84%** for KAM, and **16.02% to 60.55%** for dot. Word perplexity with the true neighborhood is **5.122 / 5.668 / 7.354**. Full-context accuracy is **75.39% / 73.96% / 73.83%** and full word perplexity **2.719 / 3.023 / 3.280**. The primary untouched neighborhood gain is **3.94969 [3.56346, 4.33836]** nats per word. The effect includes differences in content and position of the visible keys. [Equal-count factorial, exact scores and paired effects](../../scripts/replay_inputs/lambada_neighborhood_factorial/README.md)

Reusing those 256 passages for a crossover, the same six **real tokens** score **23.05%** in the sham slots and **65.63%** in their original slots for untouched Llama. The `real content × real slots` word-loss interaction is **1.39007 [1.09272, 1.69970]** nats with the actual center. Absolute scores for both center states and all three model families are available. This estimates position and content effects within the reused cohort. [Crossed scores, source-capacity stop and exact original-row replay](../../scripts/replay_inputs/lambada_neighbor_crossover/README.md)

On those same 256 cases, additive counterfactual logits predict **40.23%** joint-view exact accuracy versus **65.63%** for the actual untouched joint logits. The observed **1.39007** nats-per-word interaction divides into **−0.12754 [−0.17989, −0.08227]** from softmax normalization with the additive logits and **+1.51761 [1.23515, 1.80616]** from the actual-logit residual. This measures a within-model interaction on the reused crossover. [Exact replay, word-loss decomposition and paired intervals](../../scripts/replay_inputs/lambada_interaction_decomposition/README.md)

A separate trace reproduced all **7,680/7,680** historical scores across three model configurations before grading. At the sampled input to layer 7, **134/256** true-earlier-word and **105/256** sham-earlier-word cases exceed the registered RMS threshold in each configuration. This precedes all fitted adapter hooks and describes an observed hidden-state contrast. [Layerwise aggregates, exact checks and fixed-seed scope](../../scripts/replay_inputs/lambada_layerwise_interaction/README.md)

On the same crossed LAMBADA cohort, a symmetric edit at final RMSNorm input changes true-content, true-position exact word accuracy from **65.63% to 61.72%** versus the equally sized rotated control. Mean word NLL rises from **1.64780 to 1.85857**, a paired increase of **0.21077 [0.14765, 0.27455]** nats. The original no-op is **65.63% / 1.63346**. This tests one untouched checkpoint, with the 2,560 original scalar rows verified exactly. [Causal result and practical decision](../../scripts/replay_inputs/lambada_symmetric_edit_causal/README.md)

On the same fixed 256 passages, a separate post-RMSNorm edit raises true joint-view word NLL by **0.23493 [0.17093, 0.30090]** nats versus the equal-movement rotation. Word accuracy goes from **65.63% to 60.94%**. The pre-normalization edit with the original gains held fixed gives a **0.22975 [0.16825, 0.29341]**-nat difference. These are conditional causal estimates for one untouched checkpoint. [Full normalization contrast, rounding and custody](../../scripts/replay_inputs/lambada_normalization_causal/README.md)

### Annotated-candidate coreference on GAP

On **384** held publisher test snippets, the reader chooses between the two supplied candidate mentions. Pooled accuracy combines the two mirrored letter margins. Both-order exact requires two correct individual choices.

| Metric | Untouched Llama | Matched KAM | Matched dot |
| --- | ---: | ---: | ---: |
| Full pooled exact ↑ | 80.47% | 78.82% | 78.30% |
| Full pooled positive-pair F1 ↑ | 80.47% | 79.27% | 78.95% |
| Full pooled binary NLL ↓ | 0.43552 | 0.44380 | 0.47438 |
| Full both-order exact ↑ | 54.43% | 48.18% | 29.34% |
| Anchor-window pooled exact ↑ | 71.88% | 72.66% | 72.14% |

Full pooled accuracy KAM minus dot is **+0.52 [−1.30, +2.52]** points and binary NLL is **−0.03058 [−0.04403, −0.01665]**. Untouched full versus the fixed anchor window gains **8.59 [4.17, 13.28]** accuracy points. Nearest mention scores **51.30%**. This is marked-candidate selection on publisher examples. GAP's mention-detection task has a different input contract. [Three paired seeds, pronoun strata and exact source scope](../../scripts/replay_inputs/gap_matched_annotated_reader/README.md)

On the same scored cases, the matched **18.84 [15.45, 22.40]** point full both-order difference decomposes into **+0.52** points in pooled correctness and **+18.32 [14.50, 22.22]** points from fewer order failures. The follow-up resamples title components conditional on the three fixed seeds. [Exact decomposition and strict ties](../../scripts/replay_inputs/gap_mirror_order_audit/README.md)

#### Fresh GAP order and calibration confirmation

The independent **384-title** evaluation uses the same seven frozen checkpoints. Fit one positional offset per checkpoint without labels on a separate **96-title** split. The marked candidate contract stays fixed. [Source separation, frozen calibration and aggregate verification](../../scripts/replay_inputs/gap_fresh_order_calibration/README.md)

| Metric | Untouched Llama | Matched KAM | Matched dot |
| --- | ---: | ---: | ---: |
| Raw both-order exact ↑ | 55.99% | 50.09% | 29.17% |
| Raw pooled two-order exact ↑ | 81.77% | 81.68% | 81.60% |
| Raw assigned single-order exact ↑ | 76.04% | 72.74% | 61.89% |
| Calibrated assigned single-order exact ↑ | 81.25% | 79.95% | 80.12% |
| Calibrated both-order exact ↑ | 66.15% | 65.71% | 66.49% |

KAM minus dot is **+20.92 [17.19, 24.74]** points for raw both-order exact and **+0.09 [−0.95, 1.13]** for pooled accuracy with the registered 90% equivalence interval. The corrected single-order versus raw pooled 90% intervals are **[−3.39, +2.34]**, **[−4.60, +1.13]** and **[−3.99, +0.95]** in model order. All meet the registered **±5-point** band, with paired case disagreements in every arm. The intervals resample titles conditional on the three fixed seed pairs. [Held point estimates and interval checks](../../scripts/replay_inputs/gap_fresh_order_calibration/README.md)

The fixed-batch HiPerGator serving replay on these 384 cases measures pretokenized host p50 **20.45 / 34.79 ms** single-order / mirrored for one logical request and **87.15 / 152.43 ms** for eight. Paired median savings are **40.91% / 42.81%**, with accuracy equivalent at both workloads and the **0.05-nat** classwise NLL fidelity limit exceeded at both. The joint quality-adjusted speed gate fails. [RTX time, throughput, memory, and numerical audit](../../scripts/replay_inputs/gap_fixed_batch_serving/README.md)

Separating geometry on the same source and three checkpoints reproduces every original score bit before testing. Batch size **8→1** and **8→16** produce classwise NLL shifts up to **0.237** and **0.250** nats. Rotating the same peers within each original batch and removing the unused auxiliary mask preserve all **768** scored columns per checkpoint. Mask-only host savings are **0.35–0.41%**. Both presentations always share their original width bucket, so paired width promotion has no coverage. [Matched layout factors](../../scripts/replay_inputs/gap_bf16_layout_isolation/README.md)

At unchanged physical cardinality, changing peers retains every score bit and the timed hashed one-view schedule runs at **94.82–95.55 requests/s**, versus **49.79–50.19** for mirrored inputs on RTX. Against the exact mirrored score, the frozen-offset hashed policy loses **3.91 / 5.21 / 3.65 points** for untouched, KAM and dot. All three miss the **±5-point** equivalence criterion. Binary NLL rises **0.0701 / 0.0581 / 0.0320** nats. These are three fixed checkpoints on the same 384 titles. [Throughput, exactness and independent quality grade](../../scripts/replay_inputs/gap_fixed_cardinality_quality/README.md)

An exact conditional assignment audit gives expected calibrated one-view deficits of **2.21 / 4.17 / 3.39 points** in model order. Averaged across the fixed readers, the original balanced assignment lands **1.78 points above** fair one-view expectation and the later timed hash lands **1.00 point below**. Changing the global mirror count from 192 to 201 explains about **0.14 points**. [Exact independent and balanced laws](../../scripts/replay_inputs/gap_orientation_randomization/README.md)

### OpenBookQA source and development

Untouched Llama answers **272/358 (75.98%)** on the source-disjoint development subset and gives a four-choice conditional NLL of **0.89596**. Both frozen competence gates pass. The official 500-item test and all seven nominated checkpoints are fixed. The full-test score awaits held inference. [Publisher joins, exact accuracy rule and Llama development score](../../scripts/replay_inputs/openbookqa_source_and_development/README.md)

In a separate development source study, **58** groups have token-matched author-book distractors. Two blinded reviews agree that **28/48** groups satisfy all evidence and distractor checks, above the **24** floor. Held causal evidence capacity and model outcomes are separate. [Matched geometry and blind source grade](../../scripts/replay_inputs/openbookqa_clue_feasibility/README.md)

On the source-disjoint held audit, **46** components admit distinct donors against the registered **96** floor. The held clue comparison stops at source qualification. [Exact reservations and matched geometry](../../scripts/replay_inputs/openbookqa_held_clue_capacity/README.md)

### Science evidence baselines on publisher development

On full SciQ validation with publisher support visible, unique literal choice reaches **74.9% [72.2%, 77.7%]** over all **1,000** questions at **75.0%** coverage and **99.87%** correctness among answered. Question-only Jaccard corrects **32/1,000** at **8.0%** coverage under the same strict tie rule. On **760** source-exclusive SciTail development rows, fixed Jaccard has **67.6%** balanced accuracy. In a separate 13-pair matched diagnostic, Jaccard and the train-fitted contrast both score **76.9%**, with half-credit for ties. These are inference-visible source controls. [SciQ accuracy and coverage](../../scripts/replay_inputs/sciq_lexical_development/README.md) · [SciTail balanced accuracy and calibration](../../scripts/replay_inputs/scitail_lexical_development/README.md)


### PIQA physical commonsense and answer order

On all 1,838 author validation questions, the paired standard accuracy difference is **+0.15 [−0.69, +0.96] points** for KAM versus dot. Both adapters gain about eight points when the goal is supplied. In a separate letter-choice prompt, combining the two order margins puts all three readers near 85%. Requiring each order to be correct gives **62.24% untouched, 60.34% KAM and 37.58% dot**. The paired +22.76-point KAM–dot difference comes almost entirely from fewer order-sensitive failures. [Counts, intervals and exact source protocol](../../scripts/replay_inputs/piqa_matched_development/README.md)

A fixed positional offset fitted without labels on QuaRTz lifts dot’s PIQA both-order accuracy to **61.32%** and reduces the corrected KAM–dot gap to **+0.82 [−0.47, +2.13]**. The ordinary continuation benchmark above keeps its original scoring rule. [Cross-dataset correction and constant-offset limits](../../scripts/replay_inputs/letter_offset_transfer/README.md)

### Social IQa social commonsense

The complete author validation carries **+0.87 [−0.03, +1.79] points** for KAM minus dot on standard raw accuracy. Untouched Llama and KAM have nearly identical primary scores. All three gain around 11.77 points from the original context. A separate six-order letter-choice readout measures 72.67%, 72.23% and 71.02% pooled accuracy for untouched, KAM and dot. [Matched scores, log loss and source checks](../../scripts/replay_inputs/social_iqa_matched_development/README.md)

The two balanced three-order subsets agree with the six-order decision on **95.09–96.57%** of questions across the seven readers. **Zero of fourteen** cells meet both the registered agreement and accuracy equivalence criteria. [Paired quality and exact arithmetic replay](../../scripts/replay_inputs/social_iqa_cyclic_quality/README.md)

On generated hidden states, restricting the BF16 output head to the letter candidates reduces isolated synchronized projection wall time from **4,187.92 to 13.13 μs** on L4 and **694.51 to 9.29 μs** on RTX PRO 6000 at batch eight with three choices. The restricted kernels change candidate-logit bits on both devices and fail the exactness gate. The times cover the head and extraction. [Matched CUDA timings and numerical controls](../../scripts/replay_inputs/restricted_choice_projection/README.md)

The paired reduction-mode diagnostic preserves all 6,318 selected full-reference logits with either accumulation setting. Disabling BF16 reduced-precision reduction removes over 99.6% of restricted-projection mismatches and leaves **5/6,318** on both paths and GPUs. All generated winners and tie sets agree in either order. The exact-bit gate still misses. [Cross-device numeric diagnostic](../../scripts/replay_inputs/choice_projection_reduction/E373_EVIDENCE.md)

The independent integer dot oracle allocates those five disagreements to **three** correctly rounded restricted results and **two** correctly rounded stock results on both GPUs. Every residual case lies outside the numerically certified region of the conditional FP32 error interval. [Exact-real arithmetic and observed counts](../../scripts/replay_inputs/choice_projection_exact_real/README.md)

### DREAM dialogue comprehension

KAM scores **76.55%**, matched dot **75.65%**, and untouched Llama **75.39%** on all 2,040 questions in the author's development release. The paired original-order accuracy gain is **+0.90 [0.24, 1.57] points**, below the registered 2-point threshold. Hiding dialogue reduces all seven readers' accuracy by **39.90–41.57 points**. The paired option NLL difference is **+0.0046 [−0.0152, 0.0246]**, and length-normalized accuracy intervals include zero. [Full scores and sealed replay](../../scripts/replay_inputs/dream_matched_development/README.md)

The separate six-layout score replay stops early on **87.05%** of 7,777 held reader decisions and uses **3.41 of 6** layouts on average. It differs from full pooling on **3** decisions in **2/701** source components. The one-sided exact 95% component upper bound is **0.8954%**. This is gold-free agreement, measured from frozen scores. [Grouped replay and dependence sensitivity](../../scripts/replay_inputs/dream_parity_stopping_replay/README.md)

### BoolQ yes/no reading

KAM scores **81.21%**, dot **81.44%**, and untouched Llama **81.13%** on all 3,270 author development questions. The paired full-context difference is **−0.22 [−0.62, +0.17] points**. Adding the supplied passage above the title improves every reader. The paired KAM–dot difference in that passage gain is **−0.88 [−1.62, −0.12] points**. Full-context NLL is **0.5471, 0.5252 and 0.5960 nats** respectively, with AUROC near 0.93 across models. [Grouped intervals and full classification metrics](../../scripts/replay_inputs/boolq_matched_development/README.md)

### TimeDial official temporal dialogue challenge

All 1,104 challenge items have two correct choices out of four. The seven matched frozen Llama readers use the same four score-token IDs in independently checked full and carrier-only prompts.

| 2-best accuracy | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| Full dialogue, first randomized order | 69.66% | 69.44% | 65.01% |
| Full dialogue, both orders correct | 60.14% | 59.45% | 51.27% |
| Full dialogue, pool the two orders | 75.27% | 76.24% | 74.12% |
| Carrier turn only, first order | 66.21% | 65.79% | 60.48% |

KAM minus dot is **+4.44 points [2.97, 5.95]** on the author metric with all three seeds favorable. The KAM-minus-dot difference in benefit from revealing the dialogue is **−0.88 [−2.88, +1.09] points**. The matched accuracy gate passes and the context-use gate misses. [Results, figure and replay](../../scripts/replay_inputs/timedial_matched/README.md)

Pooling all four balanced TimeDial answer orders on the same panel reduces the KAM–dot lead to **+0.75 [−0.06, +1.59] points**, below the registered margin. The full-minus-options-only interaction is **+0.09 [−1.35, +1.56]**. Strict correctness in all four orders favors KAM over dot by 11.99 points, with untouched Llama at 50.91% versus KAM at 49.25%. [Exact bridge and same-panel results](../../scripts/replay_inputs/timedial_balanced_layouts/README.md)

### QuAIL four-choice reading

On all 2,164 author development questions, original-order accuracy is **73.66%, 73.77% and 73.81%** for untouched Llama, KAM and dot, respectively. The paired KAM-minus-dot delta is **−0.05 [−0.71, +0.64] points** over 119 exact-text components and three fixed fit pairs. The relative benefit of revealing the passage is **−1.17 [−2.27, −0.08] points**. The author temporal-order and duration slices both have native accuracy intervals crossing zero. [Full scores, subtype denominators and replay](../../scripts/replay_inputs/quail_matched_development/README.md)

### WinoGrande continuation and answer format

The untouched reader reaches **58.33%** after pooling both answer orders on **192** labeled training calibration cases. The invariant lexical comparator reaches **51.56%**. The registered threshold is **60%**, so this prompt's full official validation run stays unscored. [Frozen source and exact calibration stop](../../scripts/replay_inputs/winogrande_letter_calibration_stop/README.md)

A separately registered suffix-likelihood protocol clears calibration at **147/192 (76.56%)**. On all **1,267** official labeled validation items, accuracy is **72.14% / 72.32% / 72.17%** for untouched, matched KAM and dot. KAM minus dot is **+0.16 [−0.89, +1.19]** points across 821 source components and three fixed pairs. There are zero exact ties. Binary option NLL favors both adapters over untouched. The KAM-versus-dot NLL difference is **+0.00926 [−0.00149, +0.01948]** nats. [Complete evaluation, fixed prompts, and custody](../../scripts/replay_inputs/winogrande_continuation/README.md)

### Held-out token loss during native adapter refits

These later-stream diagnostics use 12 disjoint 512-token evaluation windows per domain and 128 suffix labels per window. The published full-test metrics above use their own document boundaries and scoring rules. Both fitted readers improved at identical exposure on the diagnostic streams. Perplexity below is the exponential of mean target loss. [Three seeds, natural adapter trajectories, and paired token loss](LEARNING_DYNAMICS.md#held-out-llama-acquisition)

| Domain | Untouched Llama PPL | KAM PPL | Dot PPL | Targets |
|---|---:|---:|---:|---:|
| WikiText | 8.618 | 7.649 | 7.222 | 1,536 |
| CodeSearchNet Python | 4.071 | 3.399 | 3.098 | 1,536 |
| Synthetic arithmetic stream | 3.366 | 1.767 | 1.498 | 1,536 |

On the separate 24-window-per-domain test, a matched tokenwise SiLU residual scored **1.73367** nats per target on WikiText and **1.09041** on Python, versus **1.74192** and **1.09689** for full dot. The eight-position adapter also recovered the full dot gain over the fixed support bank. The full benchmark replication uses the original prompts and targets. [24-window refits and paired diagnostics](LEARNING_DYNAMICS.md#tokenwise-silu-and-eight-token-dot-recover-the-gap)

### Local controls on full benchmarks

The matched local adapters share a frozen Llama, fit targets, trainable count and three seeds. The full five-task comparison used the original prompts and grading. Both the linear and SiLU HumanEval intervals crossed the two-point noninferiority margin. HellaSwag passed its separate paired margin at 10,042 items. [Five-task paired outcomes](LEARNING_DYNAMICS.md#independent-wikitext-and-standard-benchmark-results) · [Continuation ranking](LEARNING_DYNAMICS.md#full-continuation-ranking-matches-the-dot-reference) · [Linear paired outcomes](LEARNING_DYNAMICS.md#humaneval-limits-the-joint-benchmark-claim)

| Benchmark | Metric | Untouched | Fixed KAM | Full dot | Tokenwise SiLU | Eight-position dot | Tokenwise linear |
|---|---|---:|---:|---:|---:|---:|---:|
| HumanEval | Pass@1 ↑ | 47.56% | 52.03% | 50.00% | 50.20% | — | 49.80% |
| MBPP | Pass@1 ↑ | 49.20% | 48.33% | 48.93% | 48.93% | — | 49.07% |
| GPQA Diamond | Accuracy ↑ | 29.80% | 27.95% | 30.81% | 30.81% | — | 30.81% |
| MMLU | Accuracy ↑ | 61.19% | 61.40% | 60.57% | 60.79% | — | 60.73% |
| GSM8K | Marked exact match ↑ | 62.55% | 73.36% | 71.49% | 75.01% | — | 74.20% |
| HellaSwag | Character-normalized accuracy ↑ | 75.81% | 77.00% | 77.83% | 77.76% | — | — |
| WikiText-103 | 8K perplexity ↓ | 7.201 | 6.569 | 6.491 | 6.452 | 6.452 | **6.430** |
| GovReport | 8K perplexity ↓ | 6.859 | 6.101 | 6.140 | 6.112 | 6.103 | **6.097** |

The tokenwise linear and eight-position dot pathways passed the registered **0.5%** improvement threshold against full dot on both corpora. The linear reader's rank-eight SVD retained 12.1% of the adapter weights and scored **6.449** on WikiText-103 and **6.116** on GovReport, passing the paired 0.01-nat guardrail against the uncompressed linear reader on both. Matched 4K and 8K prefill changed under **0.1%** on both HPG GPU families. [Full-corpus compression results](LEARNING_DYNAMICS.md#rank-eight-preserves-full-corpus-quality-within-the-registered-margin) · [Matched timing](LEARNING_DYNAMICS.md#rank-eight-weight-savings-leave-full-model-prefill-nearly-unchanged) [Per-corpus estimates and paired intervals](LEARNING_DYNAMICS.md#linear-and-eight-position-controls-transfer-to-both-complete-corpora)

### Natural revision memory on an independent archive

The same three pairs of record heads were fit on earlier Eurostat releases. The holdout comprises **613 Philadelphia Fed archive addresses** across 12 unseen series and 52 observation quarters. Both heads read the same causally visible records and use explicit typed address and time features. The queried values come from published archive releases. Local arrival delays and unknown addresses are controlled interventions. [Frozen holdout and uncertainty](LEARNING_DYNAMICS.md#independent-transfer-gains-vary-sharply-across-fit-seeds)

| Metric | Dot record head | Radial record head |
|---|---:|---:|
| Exact dated record in both before and after views ↑ | 60.90% | 75.37% |
| Exact copied value in both views ↑ | 60.90% | 75.37% |
| After-update record accuracy ↑ | 100.00% | 100.00% |
| Exact record after sham update ↑ | 60.90% | 75.37% |
| Unknown-address abstention ↑ | 100.00% | 99.18% |

The **+14.46-point** joint record gain passed the average gate, with a **+9.51 to +19.36-point** crossed 95% interval conditional on these fits. Radial trailed in two of the three seeds. All before-view errors were false abstentions. Exact typed address and latest publication selected every record and abstained on all constructed unknowns across all three renderings. [Matched transfer metrics](../../results/general_benchmarks_evidence_loss/ld-revision-fed-transfer-summary.json) · [Exact comparison and score interventions](LEARNING_DYNAMICS.md#ld12-e011--locate-the-transfer-errors-in-the-abstention-decision)

Untouched Llama saw the same visible records as a table. Its joint dated-record accuracy was **47.47–50.57%** in chronological order and **36.22–37.52%** under permutation. Unknown abstention was **15.17–18.27%** across the four presentations. The two fitted heads received typed equality and age features alongside frozen Llama encodings. The full-history comparison measures an evidence-complete text interface. [Presentation-specific counts and errors](LEARNING_DYNAMICS.md#table-order-affects-full-history-recovery)

On **341** separate archive addresses, the supplied publisher series name gave **100%** paired dated-record accuracy. Exact-name-only, lexical, frozen cosine, scaled dot and scaled radial matchers all gave **0%** paired accuracy with unseen aliases under their frozen acceptance rules. Lexical ranking alone put the correct series first for **29 of 30** distinct supported alias forms. The knownness score failed to separate supported phrases from near-matching unknowns. [Disjoint alias and cutoff evaluation](LEARNING_DYNAMICS.md#maximum-similarity-fails-as-a-knownness-score)

As a follow-up on the same 341 addresses, direct catalog reading with untouched Llama resolved **30 of 30** supported alias forms in all three title orders. It chose the explicit unknown label for **zero of ten** unknown forms and the ambiguity label for **zero of four** true collision forms. [Direct catalog diagnostic](LEARNING_DYNAMICS.md#direct-catalog-reading-as-a-diagnostic)

On six new income series, the calibrated semantic verifier resolved **5 of 24** supported forms and rejected all **12** unknown and all **6** ambiguous forms. Direct catalog reading resolved **19–23** supported forms, accepted **11–12** unknown forms and selected one series for **5–6** ambiguous forms, depending on order. [Fresh verifier comparison](LEARNING_DYNAMICS.md#ld12-e014--verify-shortlist-candidates-on-six-new-income-series)

## General model benchmarks

| Capability | Benchmark | Metric | KAM (T-KAM-F) | Dot (T-WIDE) | Full prompt, n |
| --- | --- | --- | ---: | ---: | ---: |
| Language modeling | Tiny Shakespeare | Validation NLL and character perplexity | Development score below | Development score below | — |
| Language modeling | [WikiText-103](https://arxiv.org/abs/1609.07843) | Held-out NLL and perplexity | Unscored | Unscored | — |
| Broad knowledge | [MMLU](https://arxiv.org/abs/2009.03300) | Multiple-choice accuracy | 24.20% (3,398/14,042) | 24.60% (3,454/14,042) | 1,233 |
| Graduate science | [GPQA Diamond](https://arxiv.org/abs/2311.12022) | Multiple-choice accuracy | 26.26% (52/198) | 23.74% (47/198) | 1 |
| Mathematical reasoning | [GSM8K](https://arxiv.org/abs/2110.14168) | Strict final-answer exact match | 0.00% (0/1,319) | 0.00% (0/1,319) | 3 |
| Code generation | [HumanEval](https://arxiv.org/abs/2107.03374) | Unit-test pass@1 | 0.00% (0/164) | 0.00% (0/164) | 1 |
| Code generation | [MBPP](https://arxiv.org/abs/2108.07732) | Unit-test pass@1 | 0.00% (0/500) | 0.00% (0/500) | 432 |
| Repository software engineering | [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) | Issues resolved with a specified agent harness | Unscored | Unscored | — |

The five general benchmarks use the first preregistered pair of TinyStories V2 checkpoints, with about 10M parameters and 50M training bytes each. Both models used the same zero-shot prompts on HPG L4 GPUs. Each forward keeps the most recent 128 UTF-8 bytes. The last column counts initial prompts that fit in full. Read these as scores for the specified checkpoint pair and prompt protocol. The pretrained WikiText-103 comparisons appear under [held-out next-token perplexity](#held-out-next-token-perplexity). [Evaluation protocol and results](GENERAL_BENCHMARKS_PROTOCOL.md) · [Numerical summary](../../results/general_benchmarks/summary.json)

QASPER measures answers grounded in scientific papers. BRIGHT includes earth science document retrieval. Both are scored below.

### Longer context and broader data

These are newly trained, approximately 10M-parameter models. Each saw the same 134.2M bytes at a 2,048-byte context. The training mixture included prose, Python, and arithmetic. Earlier 128-byte scores use TinyStories checkpoints.

| Benchmark | Metric | KAM, 128 B | Dot, 128 B | KAM, 2,048 B | Dot, 2,048 B | Full 2,048-byte prompts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval | Pass@1 | 0.00% (0/164) | 0.00% (0/164) | 0.00% (0/164) | 0.00% (0/164) | 164/164 |
| MBPP | Pass@1 | 0.00% (0/500) | 0.00% (0/500) | 0.00% (0/500) | 0.00% (0/500) | 500/500 |
| GPQA Diamond | Accuracy | 26.26% (52/198) | 23.74% (47/198) | 23.74% (47/198) | 26.26% (52/198) | 197/198 |
| MMLU | Accuracy | 24.20% (3,398/14,042) | 24.60% (3,454/14,042) | 23.09% (3,242/14,042) | 22.92% (3,218/14,042) | 13,840/14,042 |
| GSM8K | Strict answer EM | 0.00% (0/1,319) | 0.00% (0/1,319) | 0.23% (3/1,319) | 0.68% (9/1,319) | 1,319/1,319 |

[Longer-context protocol, diagnostics, and training metrics](GENERAL_BENCHMARKS_LONG.md) · [Machine-readable results](../../results/general_benchmarks_long/summary.json)

### Learning-rate × KL factorial

The three seeds and five benchmarks were held fixed across all conditions within each backbone. Adapter cells list KAM / dot.

**SmolLM2-1.7B-Instruct**

| Benchmark | Untouched | High LR KAM / dot | High LR + KL KAM / dot | Low LR KAM / dot | Low LR + KL KAM / dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval | 28.66% | 30.89% / 29.07% | 28.25% / 29.27% | 28.05% / 27.03% | 27.64% / 28.46% |
| MBPP | 38.00% | 36.87% / 32.33% | 38.93% / 37.87% | 37.20% / 33.67% | 38.13% / 37.07% |
| GPQA Diamond | 25.76% | 24.92% / 24.41% | 26.60% / 26.26% | 26.77% / 23.74% | 26.26% / 23.06% |
| MMLU | 42.50% | 38.45% / 39.16% | 42.43% / 42.90% | 42.50% / 36.51% | 42.54% / 42.09% |
| GSM8K | 31.77% | 12.31% / 6.92% | 30.33% / 28.35% | 30.00% / 3.59% | 30.50% / 27.29% |

**Llama 3 8B Instruct**

| Benchmark | Untouched | High LR KAM / dot | High LR + KL KAM / dot | Low LR KAM / dot | Low LR + KL KAM / dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval | 47.56% | 44.11% / 47.97% | 51.02% / 49.80% | 49.59% / 48.58% | 49.59% / 50.00% |
| MBPP | 49.20% | 41.67% / 46.13% | 48.73% / 49.27% | 49.20% / 46.93% | 48.80% / 48.27% |
| GPQA Diamond | 29.80% | 28.28% / 29.63% | 28.62% / 29.46% | 28.28% / 27.61% | 28.79% / 28.45% |
| MMLU | 61.19% | 60.42% / 60.03% | 61.24% / 61.09% | 61.25% / 59.83% | 61.31% / 61.15% |
| GSM8K | 62.55% | 48.98% / 57.47% | 64.42% / 63.08% | 74.35% / 52.82% | 62.75% / 65.30% |

[Factorial report, interactions, and reproducibility records](GENERAL_BENCHMARKS_FACTORIAL.md)

### Intermediate KL at the lower learning rate

The same three seeds were evaluated at learning rate 0.00008 and KL weight 0.5. Cells list KAM / dot.

| Benchmark | SmolLM2-1.7B-Instruct | Llama 3 8B Instruct |
| --- | ---: | ---: |
| HumanEval | 28.25% / 25.41% | 52.03% / 50.00% |
| MBPP | 38.13% / 35.20% | 48.33% / 48.93% |
| GPQA Diamond | 26.43% / 23.40% | 27.95% / 30.81% |
| MMLU | 42.41% / 39.42% | 61.40% / 60.57% |
| GSM8K | 30.02% / 9.58% | 73.36% / 71.49% |

[Paired comparisons to KL weights 0 and 4](GENERAL_BENCHMARKS_DIAGNOSTICS.md#intermediate-kl-at-the-lower-learning-rate) · [GSM8K answer-format sensitivity](GENERAL_BENCHMARKS_DIAGNOSTICS.md#switching-the-requested-gsm8k-marker)

### Independent arithmetic transfer

The frozen low-rate Llama checkpoints and their untouched reference were evaluated on all 1,000 SVAMP problems. Scores use strict marked numeric exact match. Adapter cells average the same three seeds.

| Untouched | KL weight 0, KAM / dot | KL weight 0.5, KAM / dot |
| ---: | ---: | ---: |
| 80.90% | 80.57% / 62.93% | 80.00% / 77.43% |

[Transfer protocol, operator breakdown, and quantity contrasts](GENERAL_BENCHMARKS_DIAGNOSTICS.md#arithmetic-transfer-to-svamp)

### Development-selected KL on MATH-500

The KL weight was selected separately for each backbone on 512 held-out GSM8K development problems and shared between KAM and dot. The fresh test uses the 311 MATH-500 problems with integer labels. Scores are exact match averaged across the same three seeds. Both requires the same item to be correct under both answer formats.

| Backbone and selected KL | Format | Untouched | KAM | Dot |
| --- | --- | ---: | ---: | ---: |
| SmolLM2, KL 4 | `####` | 12.22% | 13.72% | 9.43% |
| SmolLM2, KL 4 | `Answer:` | 8.68% | 9.43% | 9.32% |
| SmolLM2, KL 4 | Both | 4.18% | 4.82% | 4.50% |
| Llama 3, KL 0.5 | `####` | 24.44% | 23.26% | 27.33% |
| Llama 3, KL 0.5 | `Answer:` | 29.26% | 26.26% | 26.26% |
| Llama 3, KL 0.5 | Both | 19.29% | 18.11% | 21.97% |

[Development selection, paired intervals, and test receipts](MATH_KL_TRANSFER.md)

### Full MATH-500 with a neutral answer prompt

All 500 problems use one prompt, no required answer marker, a 1,024-token cap, and the same Math-Verify grader. The KL weights were locked on development before this evaluation. Adapter scores are means across the same three seeds.

| Backbone and selected KL | Untouched | KAM | Dot | KAM minus dot (95% paired item interval) |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2, KL 4 | 22.80% | 23.53% | 22.80% | +0.73 [−1.40, +2.87] pp |
| Llama 3, KL 0.5 | 29.40% | 27.67% | 28.13% | −0.47 [−3.20, +2.27] pp |

[Full MATH-500 report and numeric outcomes](FULL_MATH500.md) · [Research plan](RESEARCH_PLAN.md)

### GSM8K prompt and grader intervention

On 512 unused GSM8K questions, both Llama adapters answered the same marked prompts at KL 0.5. Changing only the grader on the resulting text reversed the ranking.

| Prompt | Shared equivalence KAM / dot | Strict marker KAM / dot |
| --- | ---: | ---: |
| Neutral | 80.27% / 79.23% | — |
| `####` | 87.37% / 84.64% | 53.45% / 58.92% |
| `Answer:` | 86.59% / 84.11% | 46.48% / 51.89% |

[Both backbones, paired effects, and per-item records](GSM8K_FORMAT_EFFECTS.md)

### Balanced MATH answer-type replication

The neutral protocol was repeated on 478 disjoint items from the original MATH test collection, in 239 integer/noninteger pairs matched on subject and difficulty.

| Backbone and selected KL | Untouched | KAM | Dot | KAM minus dot (95% paired item interval) |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2, KL 4 | 26.57% | 25.73% | 25.45% | +0.28 [−2.23, +2.72] pp |
| Llama 3, KL 0.5 | 32.43% | 29.08% | 28.17% | +0.91 [−1.88, +3.63] pp |

The registered Llama difference in the KAM–dot gap between noninteger and integer questions was −1.53 points [−6.83, +3.91]. [Balanced cohort, figure, and paired results](MATH_ANSWER_TYPES.md)

### MuSiQue endpoint choice with earlier evidence

For each of 168 questions with two fixed candidates, a question counts as correct only if the model chooses the gold endpoint in both A/B orders. The given earlier passage determines the bridging entity. These results measure evidence-conditioned selection with supplied passages.

| Backbone and selected KL | Untouched | KAM | Dot | KAM minus dot (95% paired family interval) |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2, KL 4 | 5.36% | 4.96% | 3.97% | +0.99 [−0.25, +3.06] pp |
| Llama 3, KL 0.5 | 55.95% | 73.41% | 83.53% | −10.12 [−16.31, −3.65] pp |

A two-pass symmetric logit rule gave Llama 95.83% KAM and 95.44% dot on the same questions. With both possible earlier passages visible, Llama's four-order consistency was 8.93% untouched, 12.90% KAM and 17.86% dot. Combining the two endpoint margins at each early order gave 70.24%, 71.63% and 73.61% respectively. [Evidence swaps, label-order analysis and numeric records](PRETRAINED_ENDPOINT_CHOICE.md)

An explicit first-hop decision followed by endpoint choice gave all-four consistency of 51.79% untouched, 66.87% KAM and 72.82% dot. The architecture gap changed by −0.99 points [−10.98, +10.81] between direct and sequential choice. [Sequential composition and prompt work](PRETRAINED_ENDPOINT_CHOICE.md#separate-the-two-hops)

### TabMWP with a labeled archive table

On 128 grade-five-through-eight numerical questions, add a same-topic table from a different exercise and label it archival. The same three Llama seeds, KL 0.5, and neutral equivalence scorer apply in all conditions.

| Context | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| Current table only | 62.50% | 64.06% | 65.10% |
| Archive before current | 48.44% | 45.83% | 43.49% |
| Archive after current | 38.28% | 38.02% | 36.46% |

The archive-last condition changed the KAM–dot gap by +2.60 points [−4.80, +10.57] relative to current-only. [TabMWP archive noise, rates and paired intervals](TABMWP_ARCHIVE_NOISE.md)

On the 94-question matched subset at exact input length, replacing the same-topic archive with a different-topic archive raised KAM from 46.10% to 74.11% and dot from 43.62% to 66.31%. The paired difference between these two gains spans zero. [Exact-length control](TABMWP_ARCHIVE_NOISE.md#exact-length-different-topic-control)

On 128 fresh questions from previously unused title/header groups, typed current-table selection scored 50.78% KAM and 49.48% dot. Direct reading with the archive last scored 27.86% and 24.48%. The typed route used the correct caller-supplied record ID. [Overnight TabMWP follow-up](OVERNIGHT_ROUTING.md#fresh-tabmwp-results)

An exact-length replication on 83 of those questions raised KAM from 38.55% with a same-topic archive to 53.82% with a different-topic archive. Dot rose from 34.14% to 55.02%. The paired interval for the difference between their gains spans zero. [Fresh exact-length replication](OVERNIGHT_ROUTING.md#fresh-exact-length-replication)

### Live MuSiQue and release-clock routing

On 128 fresh questions from the publisher's MuSiQue training stratum, online sequential selection reached 65.36% KAM and 72.92% dot across all four placements. Batched mirrored selection reached 76.56% and 74.48%, with median isolated latency of 56.25 ms and 55.99 ms. The fitted adapters and their KL weights remained fixed. [Scope and deadline sweep](OVERNIGHT_ROUTING.md#live-musique-results)

On the same questions, BM25 first-hop selection followed by one endpoint call solved 68.23% KAM and 75.78% dot across all four placements at 60 ms per decision. In that paired rerun, direct solved 15.10% and 19.01% at 60 ms. The lexical route's measured median latency was 31.23 and 30.48 ms, including CPU first-hop ranking over the two supplied candidates. [Lexical routing](OVERNIGHT_ROUTING.md#one-pass-lexical-routing-follow-up)

With BM25 first-hop selection and mirrored endpoint scoring, all-four accuracy reached 93.75% KAM, 94.53% dot and 95.31% untouched. The same routes gave 78.39%, 82.55% and 89.84% within 60 ms per presentation. The BM25 single-view route was strongest at 40 ms. [Same-device deadline comparison](OVERNIGHT_ROUTING.md#mirroring-with-a-shorter-context)

With up to 20 native first-hop candidates, BM25 top one scored 40.36% KAM and 47.40% dot on verified first-hop and endpoint recovery across all four presentations within 60 ms each. A model call reranking the BM25 top two reduced deadline-constrained joint scores to 19.79% and 25.78%. [Native pool comparison](OVERNIGHT_ROUTING.md#first-hop-recall-with-native-distractors)

For these fixed A/B decisions, slicing the vocabulary projection preserved all 5,376 tested results across L4 and RTX PRO 6000 within device. The two-view median saving was 6.77–10.04 ms on L4 and 1.34–1.39 ms on RTX PRO 6000. [Hardware and parity comparison](OVERNIGHT_ROUTING.md#vocabulary-projection-for-fixed-choice-routing)

On **400,000** requests across the Fed vintage archive and four synthetic history depths, an exact live two-clock tree and a sorted-list baseline both matched the independent oracle. On the Fed panel, the tree reduced retrospective lookup p95 from **18.50 to 4.03 µs** and increased paired maintenance-plus-read time by **19.94%**. On synthetic histories with 8,192 releases per address, it reduced the latter by **88.07%**. [Live revision clocks and exact update proof](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#retrospective-lookups-during-live-updates)

### Cached retrieval on fresh native MuSiQue pools

On 88 new questions from the publisher's training split, every first-hop pool contained 20 candidates. First-hop R@1 requires both pool orders. Joint recovery requires both verified passages across all four presentations within 60 ms each. Passage embeddings were cached, and query encoding was measured live on HPG.

| First-hop retriever | R@1 | KAM joint ≤60 ms | Dot joint ≤60 ms | Untouched Llama joint ≤60 ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 69.32% | 44.70% | 52.65% | 30.68% |
| Cached dense | 88.64% | 52.27% | 64.02% | 36.36% |
| Hybrid | 81.82% | 50.00% | 60.61% | 34.09% |

The same cached dense retriever gave KAM a gap of −11.74 percentage points versus dot [−18.38, −4.58] and +15.91 versus untouched [+9.52, +23.40] on this stratum. Hybrid led at R@3, 97.73% versus 95.45% for dense. The 12-question development split is reported separately. [Full comparison, timings and paired results](MUSIQUE_CACHED_RETRIEVAL.md)

### Routing capacity and nonlinear transfer controls

On controlled additive coordinates, the five seed-matched SiLU fits solved all 1,280 in-range binding quartets and zero when both cues were scaled by 1/8. The verified explicit SiLU construction solved all 1,280 in both conditions. On a second disjoint panel, projecting the frozen learned score onto its two-cue interaction solved all 6,400 quartets spanning five magnitude conditions. The projection folded into one wider hidden layer and reproduced all signs in float64. [Magnitude transfer and readout intervention](SILU_MAGNITUDE_TRANSFER.md)

With the verified first passage supplied on 96 new MuSiQue relation families, native KAM recovered the endpoint in both orders on 68.40%, and reading the full KAM bank also gave 68.40%. Explicit dense dot reached 74.31%, and limiting dot to four live keys gave 71.88%. Their paired difference was −2.43 points [−6.94, +2.08]. Untouched Llama reached 55.21%. In a separate fixed-E5 first-hop probe, frozen E5, an added linear query map and a matched SiLU map gave 76.04%, 70.49% and 70.83% R@1 on 96 unseen families at the largest fit budget. [Controlled probes and learning curves](ROUTING_BOTTLENECKS.md)

The five-seed nonlinear Q/K reranker solved **0.08%** of 512 controlled HotpotQA quartets versus **0.04%** for matched affine Q/K and **0.20%** for frozen E5. On 512 controlled 2Wiki quartets the three results were **0.00%, 0.12%, and 0.00%**. Complete native 2Wiki pair recovery was **88.75%, 89.22%, and 98.44%**. The native panel had 19 relation families and remains descriptive. [Frozen feature geometry and paired decisions](NONLINEAR_QK_EVIDENCE_BINDING.md#five-seed-hipergator-results)

With familiar grammar and role names, the matched affine and SiLU Q/K heads still solved at most **0.23%** of complete quartets on 256 additional article pairs per corpus. A convex unrestricted bilinear score fit **100%** of the training quartets at low ridge. Every tested rank and ridge solved **zero** validation quartets, and both locked scores solved **0/512** on each held-out corpus. [Language factorial](EVIDENCE_BINDING_LANGUAGE_SHIFT.md) · [Capacity and transfer](EVIDENCE_BINDING_BILINEAR_CAPACITY.md)

Untouched Llama 3 8B Instruct with full passages solved fewer than **1%** of complete binding quartets in all language conditions. In familiar grammar with familiar roles, supplying only titles raised it to **39.45%** on HotpotQA and **27.34%** on 2Wiki. E5 recovered **100%** given the annotated resolved title. A two-stage Llama name choice then E5 matched all live name-only choices and used **57.28%** and **56.09%** less paired median time than full-passage Llama on the two corpora. The full-context baseline failed the quality gate. [Mirrored contextual controls and timings](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#hipergator-results)

Pooling continuous A/B margins before choosing increased familiar full-passage completion to **70.31%** on HotpotQA and **83.20%** on 2Wiki. Pooling titles-only margins reached **95.31%** and **97.27%**. A constant offset fitted on the other corpus recovered **3.91%** and **2.34%** with full passages. This is an exploratory replay that takes both model scores. [Separate scoring policies and exact offset windows](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#what-changes-when-the-margins-are-combined-first)

On 192 fresh article pairs per corpus with explicit title rosters, pooled titles-only completed **100%** of familiar quartets in both corpora and **88.02%/95.83%** when both language cues changed. Moving the same body tokens first changed strict scores **+5.47 points [−1.17, 12.24]** on HotpotQA and **+22.14 [14.97, 29.43]** on 2Wiki, missing the cross-corpus gate. [Exact-token prompt controls](EVIDENCE_BINDING_PROMPT_LAYOUT.md#results-on-disjoint-articles)

Independent title scores saved **10.71%** and **11.39%** paired batch time against pooled A/B, with complete-quartet losses of **6.64** and **2.21 points** on HotpotQA and 2Wiki. The quality gate missed on both. Independent full-passage scoring saved about 31% and lost more accuracy. [Swap-invariant scoring and matched runtime](EVIDENCE_BINDING_POINTWISE.md#batched-hipergator-comparison)

On **100** fresh native HotpotQA questions, hard routing and full mixture both recovered **84%** of endpoints. Synthesizing the two routes added **0.00 points [−4.00, 4.00]**. The exact stopping rule reproduced every mixture choice while skipping **81%** of alternative reads. Direct selection recovered **78%** at p50 **59.5 ms**, versus **97.6 ms** for hard routing. [Natural routing and certificate](NATIVE_LATENT_ROUTE_MIXTURE.md#native-outcomes)

### Matched live-token training

At 1.05 million tokens per run, the four live-token Llama adapters were evaluated on 98,304 PG-19 target tokens and 192 fresh HotpotQA questions. Endpoint retrieval requires correctness in both A/B orders.

| Variant | PG-19 perplexity ↓ | HotpotQA endpoint accuracy ↑ |
| --- | ---: | ---: |
| Untouched Llama | 15.3979 | 42.71% |
| Soft linear | 13.6623 | 66.84% |
| Soft SiLU | 13.6628 | 67.71% |
| Top-four linear | 13.6267 | 67.71% |
| Top-four SiLU | 13.6269 | 68.06% |

Top-four selection reduced PG-19 NLL by 0.00262 nats/token [−0.00339, −0.00187] and changed retrieval by +0.61 percentage points [−1.48, +2.86], averaging over activations. SiLU supplied no material gain at this budget. All arms used a dense equal-work diagnostic implementation. [Protocol, paired effects and ICML decision](LIVE_TOKEN_FACTORIAL.md)

In a one-site replay of the top-four SiLU adapters, removal of the nonlinear query component changed strict HotpotQA retrieval by **+0.17 [−0.52, +0.87] points** at update 64 and **−0.52 [−1.22, 0.00] points** at update 256. The late-minus-early answer-margin effect was **−0.00559 [−0.01074, −0.00043] logits**. PG-19 loss changes had intervals spanning zero. [Native intervention and realized query geometry](LIVE_TOKEN_EVEN_INTERVENTION.md)

Two independent source replays matched the exact archived token sequences for all **192 HotpotQA questions** in both answer orders. All **384 presentations** retained tagged tokens from the author-marked bridge and endpoint evidence. The subsequent measurement separates weight movement on the same four tokens from movement that replaces a token. [Token qualification](../../scripts/replay_inputs/live_token_even_route/EVIDENCE_MASK_RESULT.md) · [Frozen weight measurement](../../scripts/replay_inputs/live_token_even_route/WEIGHT_OBSERVATION_PROTOCOL.md)

After **4.19M additional PG-19 training tokens per fit**, the 8K held-out perplexity was **9.561 top-four** and **9.573 soft** over **147,968 targets in 86 books**. The paired difference of **−0.127% [−0.157%, −0.098%]** missed the 1% gate. Both policies improved more than 4.5% from their initial checkpoints. [Matched continuation and validation lock](LIVE_SELECTOR_TRAINING_SCALE.md#corrected-validation-and-sealed-test)

On **5,153** LAMBADA OpenAI examples, these exact six live-selector checkpoints score **71.95% top-four** and **71.83% soft** final-word accuracy. The paired interval is **[−0.17, +0.39]** points, and the token perplexity comparison is **2.630 / 2.628**. Both policies depend on access to the earlier passage. [Native transfer, likelihood and capped-key access](../../scripts/replay_inputs/lambada_live_selector/README.md)

With fixed-memory KAM weights held constant, reassigning the values across fixed support keys raised 4K perplexity **10.95% on GovReport and 7.74% on WikiText**. Uniformly weighting the native four supports raised it **5.78% and 3.96%**. [Matched within-adapter ablation](FIXED_MEMORY_SUPPORT_ABLATION.md#matched-value-and-weight-interventions)

### Long-context top-four confirmation

Reuse the three matched linear checkpoints at 4,096-token context on 48 new PG-19 books (147,456 scored targets) and a 320-question fixed-pool MuSiQue holdout.

| Variant | PG-19 perplexity ↓ | MuSiQue endpoint correct in both orders ↑ | Mirrored-margin accuracy ↑ |
| --- | ---: | ---: | ---: |
| Untouched Llama | 11.1776 | 1.25% | 65.94% |
| Soft linear | 10.2550 | 4.90% | 68.02% |
| Top-four linear | 10.2098 | 8.54% | 68.44% |

The perplexity difference was −0.44% under both parity-gated and common-reference scoring. The exploratory mirrored-margin retrieval gap was +0.42 points [−1.22, +2.05] under parity-gated scoring and +1.25 [−0.20, +2.76] under the common scorer. At 4,096 tokens, full-reader p50 was 193.32 ms with Flash and 193.58 ms with exact sparse value reads, with 469.14 MiB of incremental peak allocation in both cases. [Backend parity, common-scorer control and ICML decision](LONG_SPARSE_CONFIRMATION.md)

### Shortlisting the top-four read

On the same 4,096-token holdout and three top-four checkpoints, eight blocks scored 22.09% of eligible token keys. Exact-key recall was 72.25%, and 40.97% of sampled head queries recovered all four. Perplexity was 10.2083 versus 10.2098 for exact top-four. Mirrored MuSiQue was 68.33% versus 68.44%. Including proxy construction and lookup, the eight-block kernel took 87.50 µs versus 49.63 µs for Flash at 4,096 tokens. It beat Flash in isolation at 8,192 tokens. Batch-one full-reader latency and allocation offered no improvement. [All three budgets, peak memory and paired comparisons](BLOCK_SHORTLIST.md)

### Replacing attention in the Llama backbone

On the same holdout with frozen weights, full-model 4K prefill fell from 196.59 ms with Flash to 194.29, 192.14 and 187.90 ms with 8, 16 and 32 layers shortlisting eight blocks. Peak allocation was 469.14 MiB throughout. PG-19 perplexity rose from 10.21 to 33.76, 174.35 and 337.74. Mirrored MuSiQue fell from 68.44% to 48.23%, 52.50% and 50.31%. At 8K, all-layer replacement cut median prefill by 9.20%. [Paired quality, kernel validation and latency](BACKBONE_BLOCK_ATTENTION.md)

### Protecting the first block

Reserving the first block inside the eight-slot shortlist raised retained dense mass from 53.19% to 93.92% on prunable queries. On the same holdout, protected depths of 8, 16 and 32 gave PG-19 perplexity of 10.49, 10.80 and 11.20, compared with Flash at 10.21. Mirrored MuSiQue was 65.31%, 59.58% and 53.33%, compared with Flash at 68.44%. In the interleaved 4K profile, protected prefill cut p50 by 1.20%, 2.23% and 4.38%, with 469.14 MiB of incremental peak allocation throughout. [Layerwise mass, paired estimates and full timing](FIRST_BLOCK_ATTENTION.md)

### Distant evidence and selective Flash

At the final choice query, protecting the first block kept 14.98% of dense attention mass on earlier evidence beyond that block. The development-selected sixteen-layer Flash mask kept 75.43%, compared with 57.49% for the periodic mask. At the same 189.27 ms 4K median prefill, selected layers improved perplexity from 10.80 to 10.48. Mirrored MuSiQue was 59.38% selected and 59.58% periodic, a −0.21-point paired gap [−4.60, +4.22]. Flash scored 10.21 and 68.44% at 193.63 ms. [Layer-head audit and matched comparison](DISTANT_EVIDENCE_FALLBACK.md)

### Flash only near the end of the prompt

On the same holdout, Flash on the final 256 queries per layer reached 61.67% mirrored retrieval versus 54.27% when Flash was applied to the preceding 256 queries. The paired difference was +7.40 points [+2.50, +12.17]. Perplexity was 11.00 versus 10.98. The final window took 189.05 ms at 4K and 411.56 ms at 8K, versus 194.99 and 447.59 ms for Flash. [Matched query placement and latency](QUERY_WINDOW_FLASH.md)

On 128 fresh questions, final-256 gave 66.41% mirrored retrieval at 4K and 44.53% at 8K, compared with 59.64% and 50.78% for protected shortlisting and 74.48% and 55.47% for Flash. On the paired 23-book PG-19 panel, final-256 perplexity was 11.93 at 4K and 11.97 at 8K. It saved 3.10% and 8.08% of measured prefill time relative to Flash. [Independent transfer and paired length effects](QUERY_WINDOW_TRANSFER.md)

On 269 questions, replacing the annotated earlier text reduced signed mirrored margin by 0.442 logits for Flash, 0.127 for the final window, and 0.016 for protected shortlisting, relative to the same replacement in nearby background. The final-window improvement in this sensitivity over protected shortlisting was 0.111 logits [+0.054, +0.167]. [Controlled evidence use](DISTANT_EVIDENCE_ABLATION.md)

All 18 CUDA graph captures reproduced eager output exactly, including on changed input. The largest measured capture speedup was 0.88% across matched batches of one, two and four at 4K and 8K. [Matched graph timing and allocated memory](QUERY_WINDOW_GRAPHS.md)

On 128 fresh HotpotQA questions, final-256 reached 49.48% mirrored retrieval at 4K versus 62.24% for Flash, a −12.76-point paired gap [−20.05, −5.47]. At 8K the paired gap was +4.43 points [−4.69, +13.54]. Prefill was 3.02% and 8.11% faster at 4K and 8K. [Linked and unlinked cross-corpus results](LONG_HOTPOT_TRANSFER.md)

### Fixed block budget and routing coverage

Four prefix pins covered every audited MuSiQue bridge mention. Relative to four matched control pins, mirrored retrieval improved by 0.78 points at 4K [−5.78, +7.49] and 0.52 at 8K [−4.23, +5.43]. Both four-pin policies increased perplexity over ordinary first-block protection. [Prefix coverage and matched scores](FIXED_PREFIX_TRANSFER.md)

On disjoint PG-19 development books, the best small proxy correction retained 91.570% of dense mass versus 91.436% for the existing protected shortlist. An exact ranking at the same fixed eight-block budget reached 92.190%. [Mass retention ceiling and per-head results](BLOCK_ROUTER_DISTILLATION.md)

Computing only causally reachable proxy tiles preserved tested routes and outputs bitwise. Multiple launches almost doubled isolated batch-one route construction at 4K, and full-model prefill changed by less than 0.17% at all tested shapes. [Kernel and full-model timings](CAUSAL_PROXY_TILES.md)

Forcing the marked earlier passage into the same shortlist budget raised 4K gold-endpoint margins over matched background pins on MuSiQue by 0.139 logits and HotpotQA by 0.354. Unlinked mirrored accuracy improved by 10.97 and 10.42 points. Linked and 8K accuracy differences included zero. [Matched evidence-block intervention](ANNOTATED_BLOCK_ROUTING.md)

With a fixed four/twelve block-budget histogram, selecting layers by dense output reconstruction reached 59.64% on 8K HotpotQA and 55.21% on 8K MuSiQue, compared with 42.71% and 55.47% for Flash. Prefill was 9.21% faster at 8K, and PG-19 perplexity rose from 10.81 to 12.60. At 4K, the same schedule reduced MuSiQue accuracy versus uniform eight by 10.94 points. [Layer budgets, latency and paired quality](LAYER_BLOCK_BUDGET.md)

On 256 fresh 8K HotpotQA questions, the locked output-selected schedule reached 53.13% mirrored accuracy versus 47.01% for Flash. Its +6.12-point gain [−2.08, +14.19] was positive in all three seeds and missed the prespecified replication criterion on uncertainty. Linked accuracy was 48.18% versus 42.19%. Unlinked accuracy was 58.07% versus 51.82%. Relative to the equal-budget alternating schedule, the overall gain was +4.56 points [−1.43, +10.55]. Median prefill fell from 444.70 to 403.43 ms with identical measured peak allocation. [Independent HotpotQA replication](HOTPOT_8K_BUDGET_REPLICATION.md)

Bitwise-gated launch tuning reduced isolated protected attention CUDA time by 12.70–18.02% on the RTX PRO 6000. Full-reader prefill saved 0.49–0.63% over the same protected policy across 4K/8K and batches one/four. [Tuned kernel and full-reader cost](SPARSE_KERNEL_TUNING.md)

In a separate profile, the tuned native attention kernels accounted for 1.73–1.89% of traced GPU activity, and feed-forward layers accounted for 32.66–34.49%. More than half the activity remained outside the assigned scopes. Runtime-length kernels reproduced tested routes and logits, cut the 24-width cold sweep from 32.26 to 2.35 s, and increased warmed full-model p50 by median 1.20–1.33% across eight real prompt lengths. [Component profiling](PREFILL_COMPONENT_COST.md) · [Cold and warm runtime-length results](RUNTIME_PREFILL_LENGTHS.md)

A separate CUDA correlation audit attributed 53.31–60.72% of traced activity to operator scopes. Packed feed-forward projections reproduced all 128 sampled logits, changed median full-model prefill by −0.05% to +0.99%, and raised incremental peak memory by 23.87–24.01%. Both BF16 routing builds preserved every checked prefix slot and output after suffix perturbation and truncation. [System parity and cost](EVIDENCE_SYSTEM_DIAGNOSTICS.md)

Moving the same earlier evidence near the endpoints on 4K HotpotQA improved protected mirrored accuracy by 9.64 points [+1.30, +18.23] and reduced Flash by 10.68 [−19.53, −1.56]. The 8K placement interactions versus Flash included zero on HotpotQA and MuSiQue. [Token-matched evidence placement](EVIDENCE_POSITION_INTERVENTION.md)

### Native long-document comprehension

On 452 QuALITY questions, final-window Flash reached 61.43% original-order accuracy and 66.59% after balancing four option positions, compared with 60.91% and 69.10% for Flash. Protected shortlisting and the reconstruction-selected layer schedule reached 58.04% and 58.78% rotation-balanced accuracy. At 8,189 tokens the final window used 415.91 ms versus 453.37 ms with Flash. [Intact articles, answer calibration and timing](NATIVE_LONG_DOCUMENT_QA.md)

On held-out QuALITY articles, the fitted two-pass margin gate deferred 1.34% of final-window predictions and recovered 0.45 points over its first pass, at 286.31 ms modeled prefill versus 301.19 ms for Flash. The other confidence gates retained a larger accuracy gap. [Predicted two-pass costs and oracle ceiling](CONFIDENCE_FLASH_DEFERRAL.md)

On a five-fold article-held-out replay of the same questions, a learned final-window rescue ranker reran 8.63% of cases and gained eight correct answers while breaking eight. The margin rule gained eight with 1.70% reruns. Both use first-pass logits and modeled timing. [Cost-aware learned rescue ranking](QUALITY_RESCUE_RANKING.md)

On 48 questions from 24 independent QuALITY articles, untouched SmolLM2-1.7B-Instruct reached 50.00% order-balanced accuracy with native dense attention, 45.83% with protected shortlisting, 52.08% with final-256 and 50.00% with final-1024. The final-256 paired accuracy interval versus dense spans zero. At 8K, Apple M5 MLX prefill was 5.13 s for native dense and 8.81 s for the gather-based final-256 implementation. [Independent reader and matched hardware transfer](QUALITY_SMOLLM2_TRANSFER.md)

On **92 untruncated MultiFieldQA-en questions**, protected prefill with eight dense prompt rows scored **34.73 F1 / 11.59 EM**, versus **42.24 / 16.30** for Flash and **31.02 / 8.33** for protected prefill. All three used the same cached decoder. The narrow window saved **7.49%** paired first-token time above 4K and missed the two-point F1 guard. [Native F1, EM and latency by length](LONGBENCH_MULTIFIELDQA.md#native-answer-results)

Across all **200** LongBench QMSum queries, **256 dense prompt queries** scored **22.40 ROUGE-L** with **8.14%** paired first-token savings at the 8K bucket. Adapted full Flash scored **23.39**, untouched Flash **22.82**, and protected prefill **20.06**. The 256-query window missed the 1.5-point quality guard. Only 28 prompts fit the full transcript plus the generation reserve. [Complete and truncated results](LONGBENCH_QMSUM.md#native-query-summarization-results)

On **96** separate native QMSum queries from 31 annotated meetings, a 2,048-token BM25 budget recovered **63.13%** of annotated tokens and scored **25.95 ROUGE-L**, against **32.53% / 22.46** for the matched head-tail policy. Intact transcripts scored **25.97** and the same-budget annotated oracle **28.05**. BM25 saved **55.74%** first-token reader time and missed the intact noninferiority confidence bound. [Native evidence and summary recovery](QMSUM_ANNOTATED_EVIDENCE_BUDGET.md#held-out-evidence-and-summary-recovery)

### Frozen attention reconstruction and sparse training checks

On 13 leave-one-book-out calibration folds, a four/eight/twelve layer allocation reduced relative squared output error from 4.755% to 4.444% at the same nominal block budget. Mass gain and output-error reduction had layerwise Pearson correlation −0.01. These are frozen-activation reconstruction metrics. [Derivation, counterexample and calibration replay](ATTENTION_MASS_AND_RECONSTRUCTION.md)

On a separate 16-book SmolLM2 panel, omitted eight-token mean summaries reduced frozen projected error by 10.71%. Live 4K perplexity was 13.58 for dense, 15.14 for protected shortlisting, and 15.07 with the mean summaries. The paired mean-summary NLL interval included zero. [Pretrained SmolLM2 reconstruction and live replay](OMITTED_BLOCK_SUMMARIES.md)

The same pretrained model assigned at least 95% of dense attention mass to the protected shortlist on 39.40% of sampled rows. The compact mathematical bound certified zero of 967,680 samples even when evaluated separately per query. [Certificate on real attention states](PRETRAINED_MASS_CERTIFICATE.md)

On eight calibration-held-out PG-19 books, the restricted dense head-group selection lowered projected error by 23.00% and live perplexity to 13.91 from 13.99 for the same-budget calibrated whole layers. Unrestricted head groups reached 13.82 and full dense reached 13.46. The prototype used Apple M5, with a separate per-presentation latency control. [Head scope, perplexity and prefill](HEAD_SELECTIVE_FLASH.md)

At the same 512 dense layer–head pairs on Llama, allowing four mixed layers raised frozen MuSiQue final-choice distant-evidence coverage from 75.43% to 78.71%. The mask was fit on the original disjoint development records. [Head-level evidence reanalysis](HEAD_EVIDENCE_ALLOCATION.md)

The fraction of MuSiQue predictions where Flash led by at most half a logit rose from 44.79% at 4K to 86.46% at 8K. The final window changed 20.05% and 51.04% of decisions at those widths, even as its median centered logit error fell. On intact QuALITY it changed 3 of 689 decisions with a Flash lead above two logits. [Decision stability across corpora](DECISION_MARGIN_STABILITY.md)

In the three-seed sparse-adapter continuation, both training arms improved PG-19 perplexity. At 8K with protected inference, training under protected attention brought perplexity to 11.87 versus 11.92 after Flash training. Flash at training and inference reached 10.44. The train-by-inference interaction in mirrored retrieval was −4.17 points [−10.68, +2.34] on MuSiQue and +0.78 [−4.69, +6.51] on HotpotQA at 8K. Protected training processed 16.7% fewer tokens per second at the median. [Matched 4K and 8K results, training fidelity and receipts](SPARSE_ADAPTER_RECOVERY.md)

### Matched evidence supervision and transfer

The matched endpoint-supervision factorial passed its prespecified fresh 8K HotpotQA criterion. With protected attention in training and inference, mirrored accuracy increased from 48.57% to 67.58% (+19.01 points [13.54, 24.48], all three seeds positive). Linked and unlinked gains were +15.36 and +22.66 points. The matched Flash arm increased from 46.74% to 80.21% (+33.46 points). Protected MuSiQue increased by 16.93 points at 4K and 8.59 at 8K. Protected PG-19 perplexity rose from 11.8016 to 11.8435 at 4K and 11.8679 to 11.9220 at 8K. [Matched results, held-out metrics and HPG receipts](EVIDENCE_LOSS.md#hpg-result-and-decision)

After evidence supervision, the protected reader reached 63.67% expected single-presentation accuracy on fresh 8K HotpotQA after calibration. A low-margin second pass reached 66.67% with an expected 1.30 prefill forwards per question, compared with 67.58% and 2.00 forwards for always mirroring. At the same forward count, a random second pass reached 64.89%. [Calibration and second-pass replay](SINGLE_PRESENTATION_CALIBRATION.md)

At 8K on HPG, the protected low-margin gate cut median reader latency from 819.54 to 413.12 ms and mean latency by 33.88%. P95 rose from 820.54 to 826.52 ms. Every timed gate decision matched the archived batched results. [Live reader timing](SINGLE_PRESENTATION_CALIBRATION.md#measured-8k-hpg-latency)

With the same low-margin requests, switching the swapped second pass from protected to Flash raised mirrored replay accuracy from 66.67% to 69.08% on fresh 8K HotpotQA and from 53.39% to 56.77% on 8K MuSiQue. [Matched forward-count crossover](EVIDENCE_CROSS_RUNTIME_FALLBACK.md)

The disjoint lexical control scored 75.78% on fresh HotpotQA using question and endpoint text, and 92.97% with the earlier text. It reached 58.59% with earlier text on MuSiQue, compared with 77.34% supervised Flash and 54.43% supervised protected at 8K. [Lexical controls and paired held-out comparisons](ENDPOINT_SHORTCUT_BASELINE.md)

On the matched 48-question intervention, supervised protected HotpotQA retained a +36.81-point advantage after removing the earlier bridge at 8K. On MuSiQue the protected 8K interaction was −0.69 points [−8.33, +6.94], while Flash earlier-bridge margin sensitivity increased by 0.154 logits [0.075, 0.238]. [Length-matched evidence edits and drift analysis](EVIDENCE_LOSS_MECHANISM.md)

On 128 disjoint 2Wiki questions, evidence supervision changed protected mirrored accuracy from 52.08% to 63.54% at 4K and from 61.72% to 52.34% at 8K. The paired change in effect was −20.83 points [−31.25, −10.16]. The lexical reference with earlier text scored 85.16%. [2Wiki length interaction and controls](EVIDENCE_LOSS_TWOWIKI_TRANSFER.md)

On the second independent 2Wiki panel, a direct route loss raised final-query protected bridge hits from 30.96% to 99.65% at 8K. Mirrored accuracy fell from 56.25% to 44.53% (−11.72 points [−19.01, −4.17]). Under Flash it fell from 66.41% to 44.79%. PG-19 perplexity shifted by at most 0.25% across 4K and 8K. [Direct supervision and actual routes](DIRECT_ROUTE_SUPERVISION.md#matched-hpg-results)

On 128 native two-hop MuSiQue challenges selected with a frozen lexical foil rule, protected endpoint supervision increased mirrored accuracy **60.68% → 77.60%** at 4K (+16.93 points [9.31, 24.44]) and **53.91% → 54.95%** at 8K (+1.04 [−7.47, 9.55]). Flash inference on the same weights gained **15.89 points** at 8K [7.34, 24.72]. The earlier-aware lexical control reached 59.38%. The protected 8K accuracy sensitivity interaction was inconclusive. [Frozen challenge and paired results](MUSIQUE_LEXICAL_CHALLENGE.md#hpg-results-on-128-frozen-two-hop-questions)

On the second 2Wiki panel, moving the same annotated bridge 512 tokens reduced route-trained 8K bridge hits **99.66% → 24.76%**. The paired shift was 61.93 points larger than for endpoint-only weights. Route-trained accuracy stayed below its matched control for both placements. The training-selected block pin improved early 4K accuracy by 4.43 points [0.52, 8.33], and its 8K interval included zero. [Fixed pin and position intervention](DIRECT_ROUTE_POSITION_TEST.md#hpg-result)

In simultaneous groups of eight 8K requests, protected margin gating raised throughput **1.23 → 1.88 requests/s**, reduced p95 **6.51 → 4.98 seconds**, and halved incremental peak allocation from 14.57 to 7.29 GiB versus full mirroring. At batch one, a matched Flash second pass increased the protected gate's p95 from 827.02 to 868.45 ms. [Batched serving](EVIDENCE_BATCHED_SERVING.md#measured-hpg-serving-results) · [Mixed-runtime timing](EVIDENCE_CROSS_RUNTIME_FALLBACK.md#measured-single-request-result) With eight simultaneous requests, the same protected-first gate with Flash reruns retained **1.83 requests/s** and **5.19 s p95**, compared with **1.87** and **5.03 s** with protected reruns. [Mixed-runtime batching](EVIDENCE_CROSS_RUNTIME_FALLBACK.md#measured-mixed-runtime-batching)

The corrected BF16 SwiGLU fusion passed **587,520 bitwise cases per shape** and matched all sampled model activations and logits. It reduced warmed full-model median prefill by **1.98–2.45%** across Flash and protected at batch sizes one and four and both widths, with approximately **6.8% higher incremental peak allocation**. [Fusion results](EVIDENCE_SYSTEM_DIAGNOSTICS.md#corrected-small-magnitude-branch)

On **66 native MuSiQue-Full answerability pairs** spanning two through four hops, 8K protected balanced accuracy was **50.25% → 49.24%** after endpoint supervision (−1.01 points [−2.91, +0.77]). At 8K the fitted model correctly identified 98.48% of supported versions and 0.00% of incomplete versions. Flash measured 49.49% → 47.73% balanced accuracy. [Native-pair metrics at 4K and 8K](MUSIQUE_NATIVE_ANSWERABILITY.md#matched-hpg-results)

Fitting the native labels directly on **128 disjoint MuSiQue-Full train pairs** changed 8K protected strict balanced accuracy from **50.72% to 39.37%** on 116 test pairs (−11.35 points [−14.71, −7.98]). Correct rejection rose **2.87% → 21.26%**, exact mirrored ties rose **3 → 172/696**, paired rank was **50.29% → 52.59%**, and PG-19 perplexity **11.8713 → 11.8648**. [Dedicated native sufficiency fit](NATIVE_SUFFICIENCY_TRAINING.md#matched-hpg-results)

On those same 116 native pairs, a fitted BM25-and-coverage control reached **77.59% within-pair rank** versus 52.59% for the protected 8K neural fit. Adding title-link features reached **61.64% strict balanced accuracy**, with 56.03% correct rejection. [Lexical sufficiency control](NATIVE_SUFFICIENCY_LEXICAL_CONTROL.md)

Holding the 8K protected sufficiency hidden states fixed and using a factored FP64 readout removed all 172 BF16 ties and raised strict balanced accuracy **39.37% → 53.45%**. On 60 exact one-support replacements, the protected late-8K model ranked **51.11%** and a disjoint-fit lexical scorer ranked **68.33%**, or **75.00%** without duplicate literal evidence. [Precision isolation and exact lexical control](SUFFICIENCY_READOUT_PRECISION.md#matched-hpg-results)

On the same dedicated protected fit with FP64 margins, a family-cross-fitted threshold moved native strict balanced accuracy **53.45% → 50.86%**. A threshold fit on native pairs transferred only **+0.56 points [−2.92, +3.91]** to exact deletions. The native all-label ceiling for correctly handling both versions was **25.00%**. [Threshold calibration and oracle](SUFFICIENCY_THRESHOLD_CALIBRATION.md#matched-results)

Reusing the BF16 SwiGLU gate passed the same device and sampled model parity checks. In the matched three-way retest, reuse lowered incremental peak allocation by **17.05–17.15%** and full-model median prefill by **1.92–2.55%** relative to the separate reference across the eight Flash/protected shape cells. [In-place timing and parity](EVIDENCE_SYSTEM_DIAGNOSTICS.md#reusing-the-gate-buffer)

On **452 four-option QuALITY questions**, protected training and inference produced **52.36% → 54.28%** original-order accuracy and **59.22% → 59.14%** rotation-balanced accuracy after endpoint supervision (−0.07 points [−2.14, +1.99]). Flash training and inference produced **59.66% → 69.32%** original-order accuracy and **68.88% → 71.02%** rotation-balanced accuracy (+2.14 [+0.07, +4.28]). [Matched checkpoint and choice-format results](EVIDENCE_LOSS_QUALITY_TRANSFER.md#matched-hpg-results)

Position-diverse direct route training recovered **42.72 points of shifted 8K bridge coverage** on 2Wiki (24.76% → 67.48%, 95% interval [+40.63, +44.72]). Against the matched varied-position endpoint-only control, accuracy fell **51.56% → 44.27%** (−7.29 points [−13.81, −0.78]). Routing recovery passed the locked criterion and endpoint noninferiority failed. [Matched inference policies, strata and perplexity](DIRECT_ROUTE_POSITION_TRAINING.md#matched-hpg-results)

On the **60 matched MuSiQue support deletions**, the supervised protected model ranked the complete context above the incomplete version **69.72%** at 1K and **54.44%** at 8K with the candidate passages near the choice. Late 8K balanced accuracy was 50.56%, and the primary ranking criterion failed. [Exact deletion and position controls](MUSIQUE_SUPPORT_DELETION.md#matched-hpg-results)

In the fixed eight-request 8K serving workload, in-place fusion raised protected-gated throughput from **1.872 to 1.909 requests/s** and lowered incremental peak allocation from **7.29 to 6.04 GiB**. Flash-gated throughput was 1.832 → 1.867 at the same peak change. All **96/96 decision margins and fallback choices** per policy matched exactly. [Matched serving comparison](EVIDENCE_BATCHED_SERVING.md#in-place-feed-forward-retest)

On the primary 8K protected MuSiQue condition, supervising four heads at weight 0.01 scored **58.07%** versus **54.95%** endpoint-only (paired +3.12 points [−2.51, +9.04]) and **50.26%** all-head at weight 0.1 (+7.81 [+2.13, +13.50]). At weight 0.1, the four-head fit retained **86.86%** of audited 8K 2Wiki bridge hits and improved accuracy **44.53% → 53.65%** versus all-head supervision. [Head-count and loss-weight comparison](HEAD_BUDGET_ROUTE_SUPERVISION.md#matched-hpg-results)

Packed top-k matched **all tested routes, BF16 outputs and 64 model logits**. Routing CUDA time increased 21.60–68.16%, and matched full 4×8K model prefill was **1,640.01 → 1,642.35 ms**. The measured greedy selector retained its speed advantage. [Exact packed-routing comparison](PACKED_ROUTE_TOPK.md#matched-hpg-results)

On **128 questions from 64 disjoint QuALITY articles**, frozen single-forward slot calibration changed primary protected accuracy **47.92% → 47.66%** (−0.26 points [−3.13, +2.60]) and improved NLL **1.4285 → 1.3675**. Four-order evaluation reached 48.96% and 1.2118 NLL. The one-forward method failed both prespecified accuracy criteria. [Independent order calibration](QUALITY_SINGLE_ORDER_CALIBRATION.md#matched-hpg-results)

At fixed 8K shortlist support, moving five points of probability mass to the known bridge instead of an equal-size neighbor group changed the route-trained mean gold margin by **−0.00033 logits** [−0.00846, +0.00781]. The same comparison moved mirrored accuracy **44.79% → 46.88%**, a paired +2.08 points [0.00, +4.69]. Every archived no-edit score and audited route matched exactly. [Matched within-shortlist intervention](GROUPED_READ_MASS.md#matched-hpg-results)

On **128 archived shifted 8K 2Wiki questions across three frozen Llama fits**, strict both-orders accuracy was **18.23%** for protected, **17.97%** with the bridge block supplied, **17.97%** after also copying its Flash values, **18.49%** after a matched background value swap, and **25.26%** with full Flash. The bridge values improved the mean gold margin by **+0.00354 logits [0.00024, 0.00684]** over the background swap. The paired accuracy effect was **−0.52 points [−1.56, +0.52]** and the value-correction criterion failed. [Oracle controls, score definitions, and HPG receipts](ORACLE_ADDRESS_VALUE_PATH.md#matched-hpg-results)

On **48 fresh WikiSQL fact swaps across the same three fits**, full Flash followed **77.78%** of short gold-row pairs and **70.83%** of original whole-table pairs, requiring both orders of both worlds. Both newline-padded 8K views scored **0/144**. Canceling the option-position term recovered only **7/144** 8K gold-row pairs. [Flash competence, layout controls, and option-order analysis](WIKISQL_GOLD_FLASH.md#gold-evidence-and-the-8k-layout)

On a compact layout admitting matched controls on all **48 WikiSQL cases**, full Flash followed **106/144 (73.61%)** fact swaps, stock protected **86/144 (59.72%)**, and the oracle address **87/144 (60.42%)**, tied with the background address. Swapping the answer cell's block values from Flash left the count at **87/144** and changed the signed margin by **−0.00301 logits [−0.00534, −0.00068]** versus the oracle address alone. The intervention uses one late layer and the terminal query. [Full matched control and sham results](WIKISQL_GOLD_FLASH.md#matched-oracle-results-on-all-48-pairs)

On the same 48 WikiSQL pairs and three frozen fits, transplanting the final-query Flash residual after decoder block 25 reached **107/144**, versus **87/144** for an equal-norm, same-position sham. The **+13.89-point** effect had simultaneous 95% interval **[+4.17, +23.61]** across six matched contrasts. Evidence-cell patches tied their shams at all three depths. [Patch effects and geometry](WIKISQL_RESIDUAL_PATCH.md#what-recovered-answers)

Crossing the fact with the donor's answer order at the same late site moved the signed recipient margin **+3.915** when orders matched and **−3.907** when they opposed. With opposite order the protected recipient followed the actual Flash donor choice in **1,146/1,152** presentations. All 48 questions and three frozen fits repeated the registered stock and same-world margins exactly. [Donor-order comparison and paired intervals](WIKISQL_CIRCUIT_GEOMETRY.md#does-the-transplanted-state-carry-a-fact-or-a-choice)

Before the answer choices, the largest Flash-to-protected single-position gain above the geometric sham was **+0.01064 [0.00269, 0.01860] logits** after block 9 on the same questions and fits. It fell below the registered +0.20-logit criterion. Protected fact-change vectors were **1.33–1.85×** as long as Flash's across depths, with cosines **0.365–0.478**. [Pre-option control and activation geometry](WIKISQL_PREOPTION_PATCH.md)

Removing direct table-to-suffix reads across all 32 layers reduced full Flash strict fact following **106/144 → 5/144** on the development panel, compared with **101/144** under the rotated edit. The gold-margin loss over rotation was **1.755 [1.450, 2.059] logits**. Protected restoration kept **86/144** and missed the advance criterion with a margin gain of **0.133 [−0.172, 0.437]**. [Development bundle and control audit](WIKISQL_EDGE_BUNDLE.md) · [Independent held protocol](../../scripts/replay_inputs/wikisql_held_edge_source/HELD_PROTOCOL.md)

On **48 independent WikiSQL test families**, the same direct cut reduced full Flash strict fact following **91/144 → 3/144**, compared with **93/144** under rotation and **87/144** under equal-count background removal. The registered margin loss was **1.884 [1.581, 2.189] logits**, positive in all three frozen fits. The interval resamples whole source families. [Held replication, controls and fidelity](WIKISQL_HELD_FLASH_EDGES.md)

In the 48-family development band screen, blocks **9–16** are the only nominee. Band deletion drops strict fact following **106/144 → 7/144** against **105/144** for rotation. Band retention recovers **77/144**, compared with **5/144** under rotated add-back. The cut and retention effects are **1.722 [1.409, 2.036]** and **1.495 [1.182, 1.808] logits**, simultaneous across eight contrasts. [Development results](WIKISQL_LAYER_BAND_DEVELOPMENT.md)

Blocks **9–16** replicate on **48 additional independent WikiSQL families**. Stock gets **90/144**, band cut **8/144**, rotated cut **102/144**, band retained **66/144**, and rotated add-back **6/144**. The two simultaneous effects are **1.891 [1.582, 2.199]** and **1.499 [1.190, 1.807] logits**. Retention misses both near-stock bounds. [Held band replication](WIKISQL_HELD_LAYER_BAND.md)


In a fresh intervention on the original development cohort, blocks **9–12** pass both cut and recovery comparisons. The effects are **+1.673 [1.359, 1.987]** and **+0.872 [0.558, 1.186] logits**. The retained half reaches **57/144**, versus **77/144** with all eight blocks retained. Only the selected half advances to a third independent cohort. [Half-band screen](WIKISQL_HELD_LAYER_BAND.md#half-band-screen)

On a third independent panel of **48 WikiSQL families**, blocks **9–12** replicate both effects. Cut and retention contrasts are **+1.670 [1.407, 1.933]** and **+0.985 [0.722, 1.248] logits**, simultaneous. Stock, all-layer cut, half retained and parent band retained recover **105, 8, 56 and 70 out of 144** strict swaps. The retained half trails the retained parent band by **9.72 [2.78, 18.06] points**. [Held half-band confirmation](WIKISQL_HELD_HALF_BAND.md)

On the original WikiSQL development families, cutting only first-block reads in blocks **9–16** keeps **106/144** strict fact swaps, equal to stock. Cutting the remaining table evidence leaves **5/144**. On 47 count- and distance-matched families, the non-anchor cut loses **1.835 [1.488, 2.188] logits** beyond the nearest-background cut. The stock mass tolerance admits zero optional background matches. [Source specificity and figure](WIKISQL_BAND_SOURCE_SPECIFICITY.md)

At fixed WikiSQL query and key states, the calibrated BF16 control matched both edit norms and passed its direction check on **191,549/192,864 (99.32%)** nonzero writes across the three fits, up from **38.01%** on the original control. This qualifies the local perturbation used by the registered donor answer comparison. The dose-only replay produced no treatment scores. [Native fidelity and comparison rules](../../scripts/replay_inputs/oracle_value_path/wikisql_fixed_route_donor/NATIVE_FIDELITY.md)

On the 48 WikiSQL development families, seven out of eight nominated evidence-write head locations recur across the three fits. The nominated pairs maximize the combined projected norm in **10/12** fit-by-block comparisons and nearly match the maximum in the other two. Every within-KV sibling search yields zero matches among **6,561** masks per comparison. The registered head-specific causal test closes before held scoring. [Repeated locations, exact matching counts and figure](../../scripts/replay_inputs/oracle_value_path/wikisql_head_specialization/GEOMETRY_RESULT.md)

Relative to the exact WikiSQL parents, continuation reduces the two-head share of projected evidence-write energy by **2.61 points [−3.09, −2.18]** despite increasing total projected energy. All eight aggregate-nominated parent head locations match untouched Llama. The parent, endpoint and untouched models are measured on the same 48 development families. [Checkpoint origin comparison](../../scripts/replay_inputs/oracle_value_path/wikisql_head_specialization/HEAD_ORIGIN_RESULT.md)

The calibrated donor answer pass reproduced the dose counts and moved the donor-oriented margin by **+0.088 logits [0.056, 0.120]** above rotation on the 48 development families. It fell below the **+0.20** advance criterion. Among the 31 families stock solved in both worlds and both orders in every fit, the donor and control each produced **0/93** strict switches in either direction. Both registered answer gates miss. [Effect, intervals and native controls](../../scripts/replay_inputs/oracle_value_path/wikisql_fixed_route_donor/CALIBRATED_EFFECT_RESULT.md)

Inside the 31-family stock-competent WikiSQL cohort, the true donor moved both orders toward the target while staying below it in **64/93** and **57/93** family–fit comparisons across the two directions. The directional control did so in **44/93** and **39/93**. Neither arm crossed in any individual order. The harder order still had a mean deficit of about **3 logits** after the true exchange. [Direction and output-gap diagnostic](../../scripts/replay_inputs/oracle_value_path/wikisql_fixed_route_donor/CROSSING_RESULT.md)

On a separate **48-family** WikiSQL panel with two genuine alternate facts, full Flash gets all three facts right across all six answer orders in **74/144 (51.39%)** family–fit comparisons. One alternate and one fit miss their thresholds, and the joint pooled result misses **60%**. The independent three-fact donor branch closes at stock competence. [Stock scores, answer orders and decision](../../scripts/replay_inputs/oracle_value_path/wikisql_three_fact_source/STOCK_RESULT.md)

Across the three frozen WikiSQL fits, each operator&rsquo;s own top-five output directions capture **89–96%** of squared continuation movement. An independent fit&rsquo;s directions capture **13–30%**, exceeding the same donor&rsquo;s parent plane for every fitted pair at all four blocks. This is a geometric measurement of the adapter weights. [Cross-fit geometry](WIKISQL_CROSS_FIT_OPERATORS.md)

Matching two genuine bridge choices and supervising the route with the question alone added **0.17 points [−0.03, +0.43]** of 8K native MuSiQue route preference. Protected 8K mirrored accuracy fell **52.34% → 50.00%** on native MuSiQue, and its lower bound missed the −5-point preservation gate. Perplexity changed **11.9143 → 11.9318**. [Question-only matched comparison](QUESTION_CONDITIONED_ROUTE_TRAINING.md#matched-hpg-results)

The [November 29 handoff](../../reports/evidence_loss_nov29/HANDOFF.md) connects these experiments to the systems results and formal specifications.

The independent 2Wiki route-preference effect was **+0.23 points [0.03, 0.42]** on 20 matched pairs. It missed the +10-point threshold and one seed was slightly negative. [Independent 2Wiki confirmation](QUESTION_ROUTE_2WIKI_CONFIRMATION.md#matched-hpg-confirmation)

Under the question-only fit, the original MuSiQue gold hit rate **7.67% → 8.81%** and rival hit rate **7.63% → 8.59%** rose together. The differentiable group preference remained **49.82%** on MuSiQue and 49.82% on 2Wiki. [Score frontier](QUESTION_ROUTE_SCORE_FRONTIER.md#matched-hpg-results)

With all eligible blocks ranked and five flexible slots, blind question BM25 retrieved the gold bridge in **64.06%** of native MuSiQue and **92.50%** of independent 2Wiki views. The respective rival hit rates were **3.12%** and **5.00%**. [All-block lexical control](QUESTION_LEXICAL_BLOCKS.md#all-block-results)

At a **1,536-token bridge displacement** on 64 native MuSiQue questions, 8K protected hit rate was **3.72% → 63.04%** after varying training positions (+59.32 points [57.93, 60.70]). Against varied endpoint-only, adding route supervision reduced accuracy **55.21% → 43.23%** (−11.98 [−19.75, −3.45]). Flash inference on the same weights also declined. [Cross-corpus position transfer](MUSIQUE_ROUTE_POSITION_TRANSFER.md#matched-hpg-results)

On the same far-position panel, combining varied placements with best-four supervision at weight 0.1 gave **32.73% bridge hits** versus 63.04% for varied all-head supervision and **54.17% protected endpoint accuracy** versus 55.21% for varied endpoint-only. Both noninferiority gates failed. Intact 2Wiki protected accuracy was 70.31% at 4K and 47.40% at 8K for the combined recipe. [Position-by-head-count factorial](POSITION_FOUR_HEAD_SUPERVISION.md#matched-hpg-results)

Sharing one 64-token route across two 32-token reads halved logical proxy scores. At **4×8K**, matched p50 changed **1,605.02 → 1,603.09 ms**, and incremental peak stayed at 3.64 GiB. The 8K protected accuracy lower bounds were −3.06 points on native MuSiQue and −3.91 on fresh HotpotQA, both below the −3-point gate. [Shared-route timing and quality](SHARED_BLOCK_ROUTE.md#matched-hpg-results)

At 4×8K, CUDA graph replay changed synchronized p50 **1,590.31 → 1,590.22 ms** for the gate-reusing protected reader and **1,753.75 → 1,755.02 ms** for matched Flash. Both missed the 2% target. Gate reuse cut per-capture reserved memory from **4.47 to 3.59 GiB**. Preserving the original rank-three output projection restored exact 4×4K parity. On that corrected cell, protected gate-reuse replay changed p50 from **789.50 to 788.43 ms**. [CUDA graph comparison](CUDA_GRAPH_PREFILL.md#hpg-results)

For one cached attention layer at **4×8K**, a 64-token trace changed **3.186 → 1.548 ms** against forced Flash, including cache writes, proxy updates and route refresh. All audited routes and outputs matched prefill across four shapes. Protected held 5.03 MiB more resident state in that layer. [Cached attention benchmark](CACHED_PROTECTED_DECODE.md#hpg-fidelity-and-latency)

The complete cached reader missed its fidelity gate. At 4×8K, cached Flash matched 940 of 952 reference token choices with zero high-confidence changes. Protected matched 935 with four high-confidence changes. Full-model timing was withheld on all four shapes. [Integrated cache result](FULL_CACHED_PROTECTED_DECODE.md#integrated-result)

Swapping a real MuSiQue bridge and an equal-length background span between two older sites raised the within-site hit rate by **40.70 points [37.99, 43.24]** after varied-position all-head supervision, versus +2.42 points for varied endpoint-only. Endpoint accuracy for the varied all-head weights was 46.35% / 49.48% under the two orders, versus 51.04% / 51.56% for varied endpoint-only. [Exact content crossover](ROUTE_CONTENT_CROSSOVER.md#matched-hpg-results)

On 32 pairs with two genuine bridges, all-head supervision raised the congruent question-and-terminal hit contrast from **+2.99 to +4.16 points** (+1.17 [0.20, 2.07]). Switching the question alone gave a **−0.09-point** supervision effect [−0.40, +0.12]. Congruent mirrored accuracy fell **63.28% → 51.04%**. [Question and candidate cue factorial](ROUTE_QUERY_SPECIFICITY.md#matched-hpg-results)

### Release-clock follow-up

On 61 public release snapshots where GitHub and PyPI timestamps changed the correct version, neither fitted arm solved both clocks in all four answer placements. Clock eligibility constraints raised this rate to 59.02% KAM and 53.55% dot. [Release-clock evaluation](OVERNIGHT_ROUTING.md#public-release-clocks)

### Held-out next-token perplexity

Each cell covers 32,768 held-out tokens from a fixed source stream. KAM and dot use the high-rate KL recipe and the same three seeds. The Wikipedia and Python rows use bounded samples of the released WikiText-103 and CodeSearchNet test splits. Arithmetic uses the fixed synthetic templates with an independent test seed. Tokenizers differ across backbones.

| Backbone and source | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| SmolLM2, WikiText-103 | 11.58 | 10.96 | 10.46 |
| SmolLM2, CodeSearchNet Python | 4.60 | 4.45 | 4.31 |
| SmolLM2, synthetic arithmetic | 3.79 | 2.56 | 2.10 |
| Llama 3, WikiText-103 | 10.17 | 8.88 | 8.74 |
| Llama 3, CodeSearchNet Python | 5.00 | 4.10 | 4.04 |
| Llama 3, synthetic arithmetic | 6.00 | 2.26 | 2.20 |

[All recipes, matched-drift controls, and efficiency measurements](GENERAL_BENCHMARKS_DIAGNOSTICS.md)

On all **289,075** WikiText-103 target tokens, 8K fixed-memory KAM had perplexity **6.569** versus **6.491** for dot. Live top-four had **6.478** against **6.492** for its matched soft control, a **0.22%** reduction that passed noninferiority and missed the **1%** superiority margin. Replacing Flash with the protected backbone on the same top-four weights raised perplexity to **7.124**. [Full 4K and 8K comparison](WIKITEXT_FULL_PERPLEXITY.md#full-publisher-test-results)

On **96** held PG-19 book windows, untouched Llama scores **15.233** perplexity. The frozen, native-continuation and reciprocally rescaled continuation rows are **13.796 / 13.506 / 13.273** for KAM and **13.859 / 12.891 / 12.750** for dot. Each continuation uses the same 64 updates per paired seed. The rescaling effect is **−0.01740 [−0.01891, −0.01590]** nats per target for KAM and **−0.01101 [−0.01267, −0.00933]** for dot. These values concern the same-text, fixed-update adaptation comparison. [Absolute scores, optimizer controls and source scope](../../scripts/replay_inputs/llama_adamw_gauge_continuation/README.md)

In a separate continuation, untouched Llama has **15.693** perplexity on **49,152** held PG-19 targets. Under a common **19.970-second** measured fit budget, KAM and dot reach **13.872 / 13.290** perplexity and **45.10% / 45.47%** next-token accuracy. They improve **0.02261 / 0.06764** nats on new text; old loss changes **−0.00271 / +0.03368** nats. Checkpoints selected to match acquisition on separate development books attain **13.949 / 14.050** on held. The achieved held gain difference has a paired 90% interval **[+0.00327, +0.00690]**, exceeding the ±0.005 equivalence region. [Fixed exposure, time-matched and development-selected results and conventional metrics](../../scripts/replay_inputs/llama_matched_acquisition_retention/README.md)

### Preserving pretrained scores on HiPerGator

SmolLM2-1.7B-Instruct is the shared backbone and untouched reference. KAM and dot each add 1,114,112 trainable parameters. Every cell reports paired means from three seeds in KAM / dot order.

| Benchmark | Untouched | Reference KAM / dot | Lower LR KAM / dot | Lower LR + KL KAM / dot |
| --- | ---: | ---: | ---: | ---: |
| HumanEval | 28.66% | 30.89% / 29.07% | 28.05% / 27.03% | 27.64% / 28.46% |
| MBPP | 38.00% | 36.87% / 32.33% | 37.20% / 33.67% | 38.13% / 37.07% |
| GPQA Diamond | 25.76% | 24.92% / 24.41% | 26.77% / 23.74% | 26.26% / 23.06% |
| MMLU | 42.50% | 38.45% / 39.16% | 42.50% / 36.51% | 42.54% / 42.09% |
| GSM8K | 31.77% | 12.31% / 6.92% | 30.00% / 3.59% | 30.50% / 27.29% |

[Preservation report and full protocol](GENERAL_BENCHMARKS_PRESERVATION.md) · [Numeric summary](../../results/general_benchmarks_preservation/summary.json)

### Shared pretrained backbone

UF Research Computing prohibits Qwen use on HiPerGator. These historical scores are retained for audit. [UF policy](https://docs.rc.ufl.edu/training/new_user_training/#prohibition-on-large-language-models-from-countries-of-concern)

Both adapters start from the same frozen Qwen2.5-1.5B-Instruct weights. Each adds 851,968 trainable parameters and trains on the same 2,097,152 subword tokens. The untouched checkpoint uses the same Qwen prompts and scoring.

| Benchmark | Metric | Untouched Qwen | KAM adapter | Dot adapter |
| --- | --- | ---: | ---: | ---: |
| HumanEval | Pass@1 | 50.61% (83/164) | 47.56% (78/164) | 42.07% (69/164) |
| MBPP | Pass@1 | 48.20% (241/500) | 33.40% (167/500) | 41.80% (209/500) |
| GPQA Diamond | Accuracy | 30.30% (60/198) | 23.74% (47/198) | 29.29% (58/198) |
| MMLU | Accuracy | 57.75% (8,109/14,042) | 54.45% (7,646/14,042) | 55.34% (7,771/14,042) |
| GSM8K | Strict exact match | 21.99% (290/1,319) | 17.29% (228/1,319) | 16.45% (217/1,319) |

[Pretrained adapter report and protocol](GENERAL_BENCHMARKS_PRETRAINED.md) · [Numeric summary](../../results/general_benchmarks_pretrained/summary.json)

### Pooled versus individual evidence training

At matched 4K training exposure, pooling the two continuous margins during continuation improved frozen 8K protected HotpotQA endpoint recall from **68.23% to 71.22%** (+2.99 points [−0.26, 6.12]) and missed the five-point primary gate. Individual both-order accuracy fell **37.11% → 8.72%**. Protected PG-19 perplexity was **11.9170 → 11.9102**, and 2Wiki mirrored endpoint recovery was **52.60% → 54.43%**. [Three-seed matched study](POOLED_EVIDENCE_OBJECTIVE.md#matched-training-and-held-out-retrieval)

### Single-pass binding readout

A center-penalized affine score on frozen contextual Llama states recovered **40.23%** and **42.58%** of complete title-binding quartets on two 512-group held-out sets. A validation-locked constant recovered **0.59%** and **1.56%**, and untouched two-pass vocabulary pooling recovered **73.44%** and **86.52%**. The new score trailed two-pass individual accuracy by **5.03** and **7.71** points, exceeding the five-point guard in both corpora. [Matched HotpotQA and 2Wiki results](ONE_PASS_BINDING_READOUT.md#locked-held-out-results)

### Shared physical KV for mirrored scoring

On the same 32 MuSiQue questions at 8K, physical prefix sharing matched **96/96** batched Flash pooled decisions including ties on both tested GPUs. On RTX PRO 6000 it cut median paired-request latency from **890 to 468 ms**, with **6.15%** faster and **15.37%** lower incremental peak allocation versus a copied cache. L4 ran **5,461 to 2,812 ms** versus batched Flash and missed the 5% copied-cache speed gate at **4.45%**. The same one question shifted between a tie and choice at 4K on both devices. [Matched device benchmark and scope](SHARED_KV_PARTITION.md#matched-hipergator-timings)

On separate 64-question HotpotQA and MuSiQue groups, guarded shared KV matched **128/128** pooled choices at each length and device and saved **47.10–49.23%** paired median time. The largest L4 4K error exceeded the calibration envelope. A separate custom Triton prefix-and-suffix scan passed its numerical checks and lost to the two-Flash implementation. [Independent fallback validation](GUARDED_SHARED_KV.md#independent-hipergator-results) · [Fused scan timing](FUSED_FORK_ATTENTION.md#microbenchmark-result)

With four rotations on **146** native QuALITY questions, physical prefix sharing matched all pooled decisions on RTX and L4. Paired medians fell **71–74%**. On blind requests above 4K, p95 rose from **1,681 to 1,966 ms** on RTX and **10,662 to 12,429 ms** on L4 because close scores reran Flash. [Native decisions, time distribution, and allocation](QUALITY_FOUR_BRANCH.md#exact-decisions-and-measured-tail-costs-on-hipergator)

On **63** new long blind QuALITY articles, the copied suffix recheck matched all **126** pooled decisions on each GPU across two repeats. It reduced p95 from **1,868 to 478 ms** on RTX and **11,848 to 2,939 ms** on L4 versus the full-replay guard. Four RTX and two L4 disagreements required full Flash, and each replay repaired a choice. Common shifts to saved candidate scores expose intervals where both approximate readers agree on the wrong answer. [Matched latency and parity](QUALITY_COPIED_CACHE_CHECK.md#independent-rtx-and-l4-results) · [Shift replay](QUALITY_COPIED_CACHE_CHECK.md#controlled-common-score-shifts)

Fusing the two-Flash partition merge saved **10–29%** in its layer microbenchmark. In the full Llama continuation with resident prefix, savings fell to **1.01–2.45%**, below the 5% warm target. Keeping the native sigmoid preserved **5,120/5,120** A/B logits. The fused sigmoid changed one unique 8K L4 choice across its five repeats. [Full-model kernel attribution](FUSED_MERGE_FULL_MODEL.md#full-layer-hipergator-results)

## Natural QA and conversational memory

**Answer EM** is the fraction of normalized answers that exactly match a reference. **Token F1** measures partial overlap with a reference answer. **Complete evidence** requires every support unit at the study's documented granularity. **Joint EM** here requires both answer EM and complete evidence. Official benchmark joint scores can use different support units and formulas. Counts below are baseline → comparison on the same cohort. A dash marks a metric without a comparable value in the scorecard.

| Dataset and slice | Matched comparison | Answer EM / accuracy | Token F1 | Complete evidence | Joint EM |
| --- | --- | ---: | ---: | ---: | ---: |
| [HotpotQA](../../reports/nonlinear_retrieval_natural/CONDITIONED_UNION.md), 1,024 fresh bridge questions | Broad top 64 → conditioned union, same reranker and FLAN-T5-small | **396 → 422** (38.67% → 41.21%) | — | 481 → 511 | 308 → 333 (30.08% → 32.52%) |
| HotpotQA, originally complete (640) | Same comparison | 351 → 347 | — | 481 → 465 | 308 → 298 |
| HotpotQA, originally incomplete (384) | Same comparison | 45 → 75 | — | 0 → 46 | 0 → 35 |
| [2WikiMultiHopQA](../../reports/nonlinear_retrieval_natural/NATIVE_TWOWIKI_RERANK.md), 1,024 native questions | Dense 128 → conditioned 128, frozen HotpotQA heads and reader | **217 → 238** (21.19% → 23.24%) | — | 320 → 383 | 149 → 165 |
| [MuSiQue](../../reports/nonlinear_retrieval_natural/MUSIQUE_SUBQUERY_ASSIGNMENT.md), 576 questions, three seeds | Direct rank → distinct assignment, same four-passage budget and reader | **48–56 → 70–73** (8.33%–9.72% → 12.15%–12.67%) | — | 61–68 → 84–87 | 22–25 → 38–42 |
| [IIRC](../../reports/nonlinear_retrieval_natural/IIRC_READER_FORMAT.md), 134 aligned questions | Generic → question-derived answer format with gold article leads supplied | **25 → 42** (18.66% → 31.34%) | — | — | — |
| [MultiHop-RAG](../../reports/nonlinear_retrieval_natural/NEWS_ARTICLE_WINDOWS.md), 384 news questions | Word-stride → one sentence center per article, annotated articles supplied | **111 → 134** (28.91% → 34.90%) | — | 46 → 69 | 16 → 31 |
| [QASPER](../../reports/nonlinear_retrieval_natural/QASPER_BINARY.md), 74 binary questions | Always yes → dense top-two paragraphs in supplied paper | **48 → 47** (64.86% → 63.51%) | — | — → 26 | — → 15 |
| [TimeQA](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#timeqa-prose-and-same-entity-date-collisions), 640 held-out entity contrasts | Dated dense → learned date-aware ranking | **80 → 184** (12.50% → 28.75%) | — | 117 → 261 | 49 → 126 |
| [TempReason](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#tempreason-fact-text), absolute, 384 noisy cases | Dense top two → time and entity rules, same reader | **147 → 358** (38.28% → 93.23%) | — | 320 → 384¹ | — |
| TempReason, relative, 384 noisy cases | Same comparison | **110 → 327** (28.65% → 85.16%) | — | 133 → 380¹ | — |
| [LongMemEval-M](../../reports/nonlinear_retrieval_natural/LONGMEMEVAL_READER_BUDGET.md), 470 answerable | Dense prefixes → query windows, fixed 512-token budget | **28 → 41** (5.96% → 8.72%) | **9.97% → 13.56%** | — | 23 → 36 |
| [TIME-Lite](../../reports/nonlinear_retrieval_natural/TIME_LITE_CONTEXT.md), dialogue, 220 | No context → dense windows, FLAN-T5-base | **63 → 85** (28.64% → 38.64%) | — | — | — |
| TIME-Lite, news, 210 | Same comparison | **84 → 140** (40.00% → 66.67%) | — | — | — |
| TIME-Lite, wiki, 66 | Same comparison | **23 → 26** (34.85% → 39.39%) | — | — | — |

¹ TempReason evidence means the selected facts contain an accepted answer string. HotpotQA answer EM was totaled from the exactness flags in the [archived replay](../../results/nonlinear_retrieval_natural/conditioned_union_v1/replay.json.gz). LongMemEval-M F1 comes from its [numerical summary](../../results/nonlinear_retrieval_natural/longmemeval_m_reader_budget_v1/summary.json). MuSiQue ranges are across seeds. Its four-hop joint score was **0/160** for each seed in this comparison. HotpotQA joint EM gained **2.44 percentage points** (95% paired interval **+1.17 to +3.81**) overall and fell **1.56 points** (**−2.66 to −0.63**) on complete pools. Filling the missing QA F1 and official support metrics requires a scorer replay with the corresponding answer text and support units.

### Scientific claim verification

On the **300** labeled SciFact development claims, reciprocal-rank fusion recovered **90.75%** of annotated abstracts at top four with **3.03 ms** serial retrieval p50. On the same fused pools, joint evidence plus stance on 188 evidence claims was **51.42%** KAM, **51.06%** dot and **48.40%** untouched Llama. Three-way macro F1 was **49.62 / 49.81 / 50.15**. KAM's paired joint gain missed the three-point superiority gate. [Recall, abstention, verification, and oracle abstract controls](SCIFACT_VERIFICATION.md#full-corpus-and-frozen-reader-results)

On **182** matched evidence-bearing SciFact claims, masking the annotated rationale instead of the same number of nearby nonrationale tokens reduced the correct stance log odds by **2.19** nats for KAM and **1.83** for dot. With the rationale supplied directly, contradiction accuracy was **19.13%** and **19.67%**. [Position and token-budget controlled comparison](SCIFACT_RATIONALE.md#matched-evidence-removal-results)

On all **289,075** WikiText-103 targets, forcing top-four inference on soft-trained weights increased perplexity **0.64%**. Switching top-four-trained weights back to soft increased it **2.14%**. The usual train-and-serve comparison still favored top four by **0.22%**, and mirrored HotpotQA and MuSiQue had no positive diagonal effect. [Frozen train–inference crossover](LIVE_SELECTOR_TRAIN_INFERENCE.md#fixed-weight-crossover-results)

On **59** original multi-span QMSum questions, additive and greedy dense selection recovered **17.10% and 16.92%** of the least-covered span at a fixed 2,048-token budget. They scored **24.92 and 25.14 ROUGE-L**. An annotated selector at the same budget reached **83.32%** and **27.44**, respectively. [Native multi-span retrieval, summary quality, and latency](QMSUM_ASPECT_COVERAGE.md#held-out-multiple-span-results)

On **49** held-out multi-span QMSum queries, supervised span balancing reached **30.93%** minimum-span recovery versus **27.92%** from matched pooled training and **32.16%** from frozen full-query E5. The paired balanced–pooled gain missed the five-point gate. [Author-annotated publisher test](QMSUM_SUPERVISED_SPAN_BALANCE.md#locked-publisher-panel-outcomes)

On those 49 QMSum queries, an exact eight-chunk selector with annotated spans could reach **54.70%** minimum-span recovery inside the E5 top 16, **67.24%** inside the top 24, and **86.14%** across the full transcript. At top 16, even keeping every candidate increased the union minimum only to **55.03%**. [Candidate and selection ceilings](QMSUM_SHORTLIST_CEILING.md#where-coverage-becomes-available)

On **512 article pairs per corpus**, matched SiLU Q/K yielded a correctly signed joint interaction on **41.99%** of controlled HotpotQA quartets and **35.90%** of 2Wiki quartets. Removing all three nuisance components cannot recover more while preserving that interaction. A separate contextual layout replay found a correctly signed pooled interaction in all **192/192** cases for each corpus and condition. [Evidence binding mechanism and intervals](EVIDENCE_BINDING_INTERACTION.md#results-from-the-frozen-gpu-scores)

Training the bilinear score directly on its interaction component reached **49.80%** right-sign HotpotQA and **42.19%** 2Wiki. Changes versus the matched ordinary per-view objective were **+0.78 [−0.98, 2.54]** and **0.00 [−1.17, 1.17] points**. Both fits solved zero complete quartets on the two 512-case panels. [Matched joint loss](EVIDENCE_BINDING_JOINT_LOSS.md#matched-objective-result)

On **1,051 TEMPO questions** across three complete domains, full-corpus whole-query nDCG@10 was **17.24 History, 17.03 History of Science and Mathematics, and 7.15 Travel**. On **68** History questions with multiple explicit years and audited steps, year branches improved all-step recovery **13.24% → 16.18%**, or **+2.94 [−4.41, 10.29] points**, and missed the gate. [Corpus, scope, and paired results](TEMPO_TEMPORAL_RETRIEVAL.md#results-with-all-corpus-documents-eligible)

On the full temporal corpora, hybrid TEMPO History reaches **30.43%** all-step@10 versus **18.94%** lexical and **28.26%** dense across 322 audited questions. The **+11.49 [7.76, 15.53] point** hybrid gain passed. HSM and Travel missed the corresponding all-step gates. [NDCG, per-domain coverage and separate GPU timing](TEMPO_TEMPORAL_RETRIEVAL.md#complete-dense-and-hybrid-results)

On **84** archived Mathlib addresses, KAM's short clock router and exact lookup improved paired edition accuracy from **0.40% to 44.05%** on absolute dates, and from **0.00% to 36.51%** on relative dates. Ambiguity abstention was **15.48%/0.00%**, so the overall gate failed. The direct and routed GPU times averaged **127.50 and 8.69 ms** per presentation. [Clock-routing and abstention breakdown](MATHLIB_CLOCK_ROUTING.md#locked-outcomes-on-the-84-archived-addresses)

Balancing all six clock-choice layouts on the same **84** archived addresses lifted KAM absolute edition-pair accuracy from **44.05% to 87.70%** and abstention from **15.48% to 54.76%**. Every arm still returned a clock on every ambiguous relative request. [All rotated layouts and relative diagnostic](MATHLIB_CLOCK_ROUTING.md#results-across-all-answer-positions)

On **204** held-out ExplainMeetSum queries, the learned duplicate-evidence score reached **0.809 AUC** on labeled witness pairs versus **0.644** for cosine. Every validation-selected diversification penalty was zero. The chosen selectors matched frozen E5 at **39.76%** minimum central-evidence group coverage, compared with **30.22%** for BM25. [Locked selection and matched coverage](EXPLAIN_MEETSUM_DIVERSITY.md#locked-held-out-result)

On **112** real Mathlib declaration addresses, KAM and dot scored **2.68% and 1.49%** on paired absolute commit/publication choices and **0%** under relative wording. Keeping only the two versions at the correct address moved either score by **0.30 points**. Typed eligibility reached **100%** with explicit query fields. [Publication timestamp and edition failure decomposition](MATHLIB_RELEASE_CLOCKS.md#matched-results-on-112-declaration-addresses)

## Retrieval and structured memory

On the **crates.io retained history** benchmark, BM25 top-64 plus an exact cutoff reader solves **43/45** held pairs at both dates and under both evidence orders, compared with **26/45** at top-16. The gain is **+37.78 [21.28, 58.14]** points over eight donor dyads. Full typed lookup solves **45/45**, cutoff-blind latest **14/45**, and SemVer with the correct cutoff **42/45**. The benchmark measures evidence recovery under two retrieval budgets. [Held method and scope](../../scripts/replay_inputs/crates_temporal_cutoff_benchmark/README.md) · [Source qualification](../../scripts/replay_inputs/crates_retained_history_qualification/README.md)

On the independent **CRAN retained-release development** cohort, two typed solvers match **42/42** exact endpoints and **21/21** pairs on the complete 258-row bank. The latest-publication baseline scores **41/42**, with one interval-overlap abstention. Cutoff-blind and current-version guesses score **6/42** each. At eight rows, exact package plus fixed hash reaches **18/21** strict paired answer presence, and BM25 reaches **12/21**. BM25's **5/12** changed subset misses the prespecified floor of eight. Typed top-eight selects both answers in all pairs and includes both complete higher-version visibility certificates in **14/21**. [Full endpoint and row-budget metrics](../../scripts/replay_inputs/cran_cutoff_development/README.md) · [Formal interval certificate](../../scripts/replay_inputs/temporal_interval_certificate_lean/README.md)

For the scoped **O*NET** known/absent test with eight visible records, strict paired exact is **15.63% / 15.28% / 17.71%** for untouched Llama, matched KAM and dot across **96** held title pairs. KAM minus dot is **−2.43 [−6.43, +0.75]** points, conditioning on the three fitted seeds and resampling 11 occupation families. The exact typed authority solves **96/96**. [Exact owner, abstention, repeated-title scores and controls](../../scripts/replay_inputs/onet_knownness_reader/README.md) A hindsight threshold from the original grid raises KAM from **44/288 to 48/288** and leaves dot at **51/288**. Allowing a distinct hindsight threshold per pair caps KAM at **98/288** and dot at **84/288**. [Threshold and ranking diagnostic](../../scripts/replay_inputs/onet_threshold_feasibility/README.md)

Hit@k asks whether a target appears in the first k results. Complete recall@k asks whether every required target is present. Recall@k measures the fraction of relevant targets recovered, and nDCG@k also rewards placing them near the top. Structured exact accuracy checks a discrete answer, such as a count or snapshot.

| Dataset | Metric and comparison | Matched result |
| --- | --- | --- |
| [BRIGHT](../../reports/nonlinear_retrieval_natural/BRIGHT_PASSAGE_WINDOWS.md), economics / earth science / psychology / sustainable living (428 total) | Hybrid nDCG@10 on a 0–100 scale, head → multiple windows | 15.79 → 19.05 / 17.79 → 23.01 / 10.61 → 15.01 / 12.19 → 13.48 |
| BRIGHT, same domains | Recall@64, same comparison | 32.70% → 35.62% / 35.81% → 42.20% / 20.81% → 27.95% / 30.52% → 34.05% |
| [IIRC](../../reports/nonlinear_retrieval_natural/IIRC_MATCHED_SEQUENTIAL.md), 153 | Complete recall@2, sequential → joint scoring | Neutral 62 → 66, title-aware 65 → 73 |
| [LongMemEval-S](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#conversational-memory-and-annotation-clocks), 470 answerable | Complete session recall@5, BM25 → E5 | 390 → 430 |
| [LongMemEval-M](../../reports/nonlinear_retrieval_natural/LONGMEMEVAL_M.md), 470 answerable | Complete session recall@5, nested 64 sessions → full | 423 → 350 |
| [NoLiMa-derived probe](../../reports/nonlinear_retrieval_natural/CROSS_DOMAIN_TRANSFER.md#controlled-reduction-in-lexical-overlap), depth 64 | Dense hit@2, clean → lexical decoy | One-hop 9 → 6/56, two-hop 6 → 3/44. Clean direct control 56/56. |
| [TimelineQA atomic](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#seeded-lifelogs-and-conflicting-provenance), 576 generated cases | Dense hit@1 at depth 256, authentic → false displayed date | 438 → 312 |
| [TimelineQA counts](../../reports/nonlinear_retrieval_natural/TIMELINEQA_COUNTS.md), 380 generated cases | Exact count with false dates, displayed → trusted source month | 0 → 380. Dense complete recall@8 under false dates was 97/288 among positive cases. |
| [BABILong](../../reports/nonlinear_retrieval_natural/BABILONG_REPLAY.md), 64k context, eight windows | Exact denotation plus nonempty witness, E5 → grammar-filtered E5 | QA2 1 → 41/100, QA3 0 → 3/86, QA7 45 → 91/100, QA8 64 → 95/100. Complete structured replay agreed on 1,200/1,200 across tasks and lengths. |
| [UnSeenTimeQA](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#executable-labels-for-fictional-event-schedules) | Exact answer-set agreement, deterministic schedule replay | 3,600/3,600 easy/medium serial, 2,693/2,700 hard serial, 2,618/2,700 hard parallel from text-derived dependencies |
| [UnSeenTimeQA duration swaps](../../reports/nonlinear_retrieval_natural/DURATION_POINTER.md), 1,173 pairs | Both event pointers exact, learned dot / radial given typed inputs | 52.77% / 49.53% |
| [Philadelphia Fed vintages](../../reports/nonlinear_retrieval_natural/TEMPORAL_DATASETS.md#real-revision-and-abstention) | Exact release, dense → semantic identity plus exact date guard | Known canonical 208 → 320/320, known paraphrases 130 → 80/320. Unavailable canonical and paraphrase each 0 → 160/160 correct abstentions. |
| [Dallas Fed OECD GDP](../../reports/nonlinear_retrieval_natural/TEMPORAL_RELATIVE_CLOCK.md), 584 questions × two recodings × three seeds | Exact address and value, radial signed log → relative mean signed log | 42.44% → 57.56% at depth 48 |
| [Eurostat unemployment and industrial production](../../reports/nonlinear_retrieval_natural/ADDRESS_LOCAL_CLOCK.md) | Strict archived snapshot accuracy, mixed dot clock → clock plus within-address fact rank | Unemployment 3.01% → 81.37%, industrial production 0.20% → 91.35%, with typed archive inputs |
| [Eurostat text routing](../../reports/nonlinear_retrieval_natural/EUROSTAT_TEXT_ROUTING.md), 864 answerable authored prompts | Exact snapshot, dense → dense address plus parsed month and exact cutoff | 114 → 864. Separate gates answered 648/864 and refused all 324 tested unsupported or ambiguous prompts. |
| Project revision memory | Selective correctness under held-out aliases | Conservative registry gate answered 48/192 supported prompts and refused 576/576 unseen-identity prompts. [Registry results](../../results/nonlinear_retrieval_natural/release_registry_sample_v1/summary.json) |

PG-19 supplied the BABILong filler and Wikipedia supplied the indexed QA corpus. Their reported scores apply to the downstream tasks. The [dataset portfolio](DATASET_PORTFOLIO.md) also lists prospective datasets, including RULER.

## Direct model and controlled tasks

In a generated six-skill comparison across five paired fits, 80-token hidden-regime excess log loss is **0.01997 / 0.02102** nats and unseen-function normalized MSE **0.12302 / 0.17344** for learned bank / widened dot. Both paired intervals span zero after resampling seeds and episodes, and the joint gate misses. Median fitting time is **16.646 / 12.979** seconds on L4. [Four model arms, all six metrics and independent checks](../../scripts/replay_inputs/extended_acquisition_results/README.md)

| Dataset or task | Conventional metric | Archived result |
| --- | --- | --- |
| Tiny Shakespeare | Character NLL, perplexity and bits per character, lower is better | Affine C0 / nonlinear C3 / parameter-matched linear branch at 1,000 updates, three development seeds: **1.5946 / 1.5906 / 1.5891 nats per character**. Exponentiating mean NLL gives **4.93 / 4.91 / 4.90** character perplexity. Dividing mean NLL by ln 2 gives **2.300 / 2.295 / 2.293** bits per character. The archived M4 text study reserved the test split. |
| [TinyShakespeare speaker holdout](LEARNING_DYNAMICS.md#ld06-e010--test-whether-native-text-benefits-from-learned-support-assignment) | Byte NLL / perplexity / bits per byte | Across five paired fits, top-four KAM **2.45212 / 11.6130 / 3.5377**, local MLP **2.44845 / 11.5703 / 3.5324**. Paired KAM-minus-MLP NLL **+0.00368 [0.00213, 0.00497]**. Perplexity and bits per byte derive from mean NLL. |
| [Generated revision heldout keys](LEARNING_DYNAMICS.md#ld06ld12-e033--separate-retained-information-from-learned-decoding) | Complete five-view exact cases | Original recurrent, raw append and query-only **0/64** in all three seeds. Same append state with typed conditioning **32/64**, **29/64**, **33/64**. Exact typed reference **64/64** in all seeds. |
| [Generated slot and payload split](LEARNING_DYNAMICS.md#ld06ld12-e035--isolate-slot-selection-from-arbitrary-payload-copying) | Exact present payload at an exact slot | Isolated learned copy **+17.58 pp [8.07, 26.82]** against the full-context learned copy. Exact byte copy **256/256** in every seed. The independent learned router recovered **0/64** updated slots per seed. |
| [Generated latest-write routing](LEARNING_DYNAMICS.md#ld06ld12-e036--compare-latest-write-routing-under-fresh-key-and-decoy-distributions) | Exact latest slot and null route | All three learned arms **144/144** on shifted latest-write slots and **0/48** exact null on shifted never-observed keys per seed. Exact typed lookup **48/48** null per seed. |
| [Typed key verification under shift](LEARNING_DYNAMICS.md#ld06ld12-e037--check-whether-identity-verification-avoids-false-presence) | OOD false presence and known latest slot | Unrestricted **132/144** false presences, development calibrated **29/144**, identity guard **0/144**. Guard recovered **563/576** known latest slots. Exact lookup recovered **576/576**. |
| [Signed Debian development shortlist](LEARNING_DYNAMICS.md#ld05ld12-e040--test-the-lexical-shortlist-on-signed-development-cases) | Both-date support recall at 64 | Exact typed and verbatim **749/749**. BM25 plus character-trigram fusion **747/749** on synthetic reformulations, Dice **748/749**. Warmed two-ranker p95 **11.95 ms**. |
| [Debian authored alternatives](LEARNING_DYNAMICS.md#ld05ld12-e043--compare-frozen-dense-and-hybrid-retrieval-on-authored-queries) | Both-date support recall at 64 and 128 | Lexical **83/163** and **111/163**. Frozen GTR **106/163** and **116/163**. Hybrid **117/163** and **126/163**. Matched synthetic queries had **163/163** lexical recall at both depths. |
| [Debian signed metadata augmentation](LEARNING_DYNAMICS.md#ld05ld12-e044--add-signed-as-of-candidate-metadata-to-the-frozen-shortlist) | Both-date support recall at 64 and 128 | Hybrid **126/163** and **132/163** with metadata, versus **117/163** and **126/163** with synopses. Cold encoding **155.02 s** versus **51.05 s**. |
| [Separate Debian metadata replication](LEARNING_DYNAMICS.md#ld05ld12-e048--replicate-metadata-fields-on-a-separate-development-pair) | Both-date support recall at 64 | Hybrid **127/190 → 136/190** with metadata. Dense **126/190 → 137/190**, lexical **101/190 → 106/190**. Cold encoding **52.19 s → 206.49 s**. |
| [Debian store-local addressing](LEARNING_DYNAMICS.md#ld05ld12-e052--restrict-addressing-to-the-entries-visible-in-the-writer-store) | Both-date exact associated address at depths 1 and 64 | BM25 plus trigram and metadata **83/163, 158/163** on discovery and **109/190, 181/190** on the later block. The store includes designated role records. |
| [Debian opposing addresses on a shared store](LEARNING_DYNAMICS.md#ld05ld12-e054--change-the-requested-address-while-holding-the-store-fixed) | Both addresses correct at rank one on both dates | Metadata lexical **21/81** early and **35/80** later. Cue-invariant controls **0** on both panels. Exact typed controls passed every pair. |
| [Debian balanced dense and hybrid retrieval](LEARNING_DYNAMICS.md#ld05ld12-e059--compare-frozen-dense-and-lexical-scoring-on-identical-opposing-stores) | Both addresses correct at rank one on both dates | Lexical / frozen GTR / hybrid **21/81 / 58/81 / 42/81** early and **35/80 / 51/80 / 39/80** later. [Family-dependence sensitivity](LEARNING_DYNAMICS.md#ld05ld12-e070--check-how-much-of-the-dense-gain-comes-from-large-families) |
| [Debian discovery-selected lexical-to-dense cascade](LEARNING_DYNAMICS.md#ld05ld13-e061--rerank-only-when-lexical-matchers-disagree) | Later strict pair accuracy and dense calls | **45/80** with **102/320** dense calls. Lexical **35/80**, all-GTR **51/80**. The cascade missed its retention gate. |
| [Exact partial CPU corpus ranking](LEARNING_DYNAMICS.md#ld05ld13-e060--use-a-partial-rank-that-preserves-exact-cutoff-ties) | Ordered top-128 fidelity and post-encoding ranking wall time | Exact across all **652** opaque requests under both scorers. Hybrid ranking saved **20.1% and 18.5%** in the two signed capture groups. |
| [HiPerGator exact partial CPU replay](LEARNING_DYNAMICS.md#ld05ld13-e083--replay-the-exact-corpus-selector-on-an-amd-core) | Ordered checks and fused ranking after base orderings | **1,494/1,494** exact. **90.14% and 90.95%** paired median savings for generated 32-query batches at 37,197 and 100,000 candidates on one EPYC 75F3 core. |
| [Exact Metal query embedding reuse](LEARNING_DYNAMICS.md#ld05ld13-e065--reuse-exact-queries-across-repeated-cutoff-requests) | Synchronized replay wall time and exact retrieval | **70.5%** faster at **509/724** cache hits, with exact embeddings, scores and ranks in all three pairs. Dated requests reused wording by design. |
| [GTR cold candidate encoding by token length](LEARNING_DYNAMICS.md#ld05ld13-e050--check-whether-less-gpu-padding-preserves-exact-rankings) | Encoding wall time and ordered top 128 | **236.84 → 123.15 s** on Apple Metal in the first pair. Membership matched all **652** requests. Two ordered rows changed per ranker and the adoption gate failed. |
| [GTR exact incremental Metal candidate update](LEARNING_DYNAMICS.md#ld05ld13-e057--reuse-embeddings-with-the-original-metal-batch-shapes) | Rebuild wall time, candidate bitwise equality and exact ordered top 128 | **29.91% and 44.74%** faster across two timing orders. Both preserved all **37,443** embeddings and **760** rankings per scorer. Prior cache **114.45 MB**. |
| [Angular certificate from ready embeddings](LEARNING_DYNAMICS.md#ld05ld13-e082--measure-the-angular-certificate-from-device-ready-and-host-ready-input) | Exact observed factor decisions and synchronized complete wall time on Apple M5 | **991,232/991,232** CPU decisions matched in each phase. At 64 dimensions and 65,536 pairs, device-ready Metal takes **0.701×** CPU wall time and host-ready Metal **3.173×**. Both miss the all-large-shapes speed gate. |
| [Grouped angular uncertainty](LEARNING_DYNAMICS.md#ld05ld10-e080--calibrate-angular-uncertainty-across-families-and-repeated-inputs) | Family containment, decision coverage and selective error on generated vectors | Four observations give **96.51%**, **84.19%**, and **0/62,073** nominal. Shared wrong anchors give **12,794/62,065** incorrect accepted decisions. |
| [Mathlib witnessed premise pilot](LEARNING_DYNAMICS.md#ld13-e084--score-two-lexical-methods-on-a-blinded-theorem-bank-pilot) | Recall at 1 and 3 and MRR on two source files | BM25 and character n-grams each **10/19** at 1 and **15/19** at 3 versus **12.5% / 37.5%** exact rotation chance. MRR **0.7000 / 0.6575**. |
| [FewRel held-out role binding](LEARNING_DYNAMICS.md#ld05ld13-e087--measure-matched-qk-transfer-on-natural-directed-relations) | Strict pair EM, individual role accuracy, and binary NLL on 1,142 natural pairs over three families | Affine **41.59% / 64.62% / 1.57954** and SiLU on both sides **40.15% / 63.85% / 1.29202**. Paired EM change **−1.44 [−2.66, −0.16]** points. Dev scaling gives held-out NLL **0.64963 / 0.65686** without changing rankings. |
| [Metal vs persistent CPU top-128](LEARNING_DYNAMICS.md#ld05ld13-e089--compare-exact-batched-metal-ranking-with-four-cpu-workers) | Exact generated order and synchronized elapsed time at eight queries | Four workers reduce serial CPU time **70.8% / 68.5%** at 37,197 and 100,000 scores. Resident Metal uses **2.325× / 1.590×** that time and host-ready Metal **3.981× / 3.047×**. |
| [Exact parallel signed Debian ranking](LEARNING_DYNAMICS.md#ld05ld13-e090--parallelize-complete-ranking-requests-at-eight-queries) | Exact ordered dense and FP64 hybrid top 128 and elapsed time after query encoding | **32/32** requests exact under both rankers. At batch eight, four CPU workers reduce median paired time **50.8% / 49.4%** across two cutoffs. Selector-only parallelism gives at most **1.9%** on the full stage. |
| [Frozen SmolLM2 FewRel and exact prefix work](LEARNING_DYNAMICS.md#ld05ld13-e092--separate-frozen-role-accuracy-from-prefix-reuse) | Strict natural pair EM, A/B logit fidelity, synchronized prefill time and incremental peak | **0/96** strict pairs in each text variant. **3,072/3,072** cached natural logits exact. Independent clean 12-quartet prefill comparison saves **45.2%** with median incremental peak **309 → 448 MiB**. |
| [Explicit natural-role prompt canaries](LEARNING_DYNAMICS.md#ld05ld13-e094--test-explicit-semantic-role-wording-before-fresh-natural-scoring) | Exact pooled pair accuracy on ten generated opposite-order cases | Abstract role **0/10**. Explicit role question **2/10**. Both assignments **1/10**. No fresh natural scoring. |
| [FewRel descriptor refits](LEARNING_DYNAMICS.md#ld05ld06-e096--compare-semantic-permuted-and-constant-query-features) | Strict opposite-order exact pairs and development-scaled binary NLL | Affine signed hash **41.59% / 0.64963**, semantic **42.09% / 0.64961**, permutation **44.07% / 0.68046**, and constant **45.64% / 0.62778**. The primary interval spans zero. |
| [eRST marker sensitivity](LEARNING_DYNAMICS.md#ld05ld13-e097--remove-only-publisher-gold-evidence-markers) | Complete literal pairs and paired marker-mask correctness | Static marker rule **3/12** literal pairs. On five fully maskable pairs, **3/5 → 0/5**. On 17 individually maskable source items, **9/17 → 0/17**. |
| [One-shot exact prefix append](LEARNING_DYNAMICS.md#ld05ld13-e098--remove-spare-capacity-from-the-prefix-branch) | Natural A/B logit fidelity, synchronized prefill and incremental peak | **864/864** exact logged A/B values per comparator. Against original prefix reuse, median paired incremental peak **−40.6%** and elapsed **−4.8%**. Median elapsed **181.91 → 174.86 ms**, peak **452.53 → 268.59 MiB**. |
| [Frozen SmolLM3 on FewRel](LEARNING_DYNAMICS.md#ld05ld13-e100--use-explicit-role-phrasing-with-a-frozen-larger-reader) | Complete pair exactness on 48 fresh primary pairs | Generic **0/48**, explicit role **31/48**, and complete assignment **21/48** with four-view pooling. Strict unpooled **0/48**, **0/48**, and **5/48**. |
| [Fewer explicit-role views](LEARNING_DYNAMICS.md#ld05ld13-e101--check-two-view-reductions-on-sealed-reader-outputs) | Retrospective two-vs-four paired exactness with retained logits | **30/48 vs 31/48**. Gap **−2.08 [−16.67, +12.50]** points. The eligibility rule misses. |
| [Recorded Wikidata temporal source](LEARNING_DYNAMICS.md#ld09ld12-e103--qualify-an-independent-film-title-history-pilot) | Strict change and stable-control source capacity | **0/3** original complete rosters and **4/5** independent film rosters. Twenty verified film snapshots. Source qualification only. |
| [Typed film-title revision replay](LEARNING_DYNAMICS.md#ld09ld12-e106--execute-exact-typed-film-title-changes-at-two-dates) | Exact owner set, singleton identity and action on fixed captured histories | **18/18**, **12/12**, and **18/18**. Chronological replay solves **4/4** paired changes. Early, late and last-writer controls each solve **0/4**. |
| [Generated prefix choice and timing](LEARNING_DYNAMICS.md#ld05ld13-e104--separate-bitwise-from-decision-level-prefill-crossover) | Decision parity, paired wall time and incremental peak | **168/168** timed decisions agree, with **126/336** answer logits changing. Three of six practical cells pass. At batch 4, 384 tokens and 75% overlap, **0.517×** wall and **1.078×** incremental peak. |
| [Generated active and passive role binding](LEARNING_DYNAMICS.md#ld05ld13-e105--separate-voice-conditioning-from-key-conditioned-noise-rejection) | Strict both-voice paired completion on 48 long reversed-role units, five paired seeds | Full both-SiLU **48/48 per seed**, affine **0/48**. Key-SiLU alone solves the marked-record comparison. Printed event-key equality is provided. |
| [Generated valid event-key swap](LEARNING_DYNAMICS.md#ld05ld13-e107--verify-that-predictions-follow-a-changed-valid-event-key) | Correct changed-reference decisions on 192 views per frozen seed, plus invalid-key abstention | Canonical **192/192**. Changed valid key **0/192** unmasked, **192/192** with the exact mask and same frozen weights. Guard abstains on **960/960** invalid views per seed. |
| [Fresh FewRel two-view retention](LEARNING_DYNAMICS.md#ld05ld13-e109--test-two-view-retention-with-real-inference-batches) | Gold pair exact match, reference agreement, and view reduction on 288 fresh pairs | Four **163/288**. Fixed two **147/288**, **−5.56 [−11.81, +0.69]** points. Adaptive **163/288** and **576/576** reference decisions, saving **6.16%** of views. No policy reaches the timing gate. |
| [Balanced generated key supervision](LEARNING_DYNAMICS.md#ld05ld11ld13-e110--train-on-balanced-valid-address-swaps) | Strict exact valid-key swap recovery, five paired seeds | Balanced **48/48 per seed** versus canonical **0/48**, under the same context and exposure budget. Separate guard abstains **3,840/3,840** invalid queries. |
| [FewRel sentence context on two frozen readers](LEARNING_DYNAMICS.md#ld05ld13-e116--compare-native-sentence-dependence-on-hpg-llama) | Four-view pooled exact match on the same 72 pairs, intact / masked names / only names and relation | SmolLM3 **37 / 24 / 43**. Llama **58 / 45 / 44**. Llama intact-minus-names **+19.44 [9.72, 29.17]** points. |
| [Balanced key supervision dose](LEARNING_DYNAMICS.md#ld05ld11-e114--measure-the-amount-of-paired-address-supervision) | Strict both-address accuracy and invalid abstention | **6.25%** changed exposures solves all ordinary-length seeds. **12.5%** clears all valid stress panels. Exact invalid-key guard **3,840/3,840**. |
| [Matched small-decoder contextual geometry](LEARNING_DYNAMICS.md#ld00ld01ld05-e115--test-normalized-and-nonlinear-contextual-projections) | Exact width-80 association and secondary copy | Q-only SiLU **23.11%** versus **23.05%** in both bank strata. Δ **+0.07 [−2.54, +2.60]** points. |
| [Keep four SmolLM3 views with shared prefix](LEARNING_DYNAMICS.md#ld05ld13-e117--reuse-the-full-four-view-prefix-without-discarding-evidence) | Synchronized elapsed, incremental peak and exact raw outputs over 36 natural quartets | One-shot vs full **0.455×**, **0.420×**, **864/864** logits. Versus old cache **1.004×**, **0.731×**, **864/864**. Full versus cached generated **51/64** bits and no decision changes. |
| [Fixed-width delayed-copy phase](LEARNING_DYNAMICS.md#ld04ld05-e118--separate-absolute-position-from-width-at-fixed-weights) | 1,024 fresh generated episodes, three fitted seeds, same width-80 tokens | SiLU Q/K minus dot **−0.78** points at native positions and **+8.40** after a common −32 shift. Restored difference **+9.18 [4.66, 14.19]** points. |
| [Delayed-copy position localization](LEARNING_DYNAMICS.md#ld04ld05-e120--localize-phase-dependence-on-fresh-copy-episodes) | 16 interventions on 1,024 fresh width-80 episodes and three fixed checkpoint pairs | Restored SiLU-over-dot advantage **11.56 [9.77, 13.41]** points for the full shift, **6.97** for event-only, **0.00** for query-only. |
| [Two-token delay code transfer](LEARNING_DYNAMICS.md#ld04ld05-e123--separate-shift-invariance-from-unseen-delay-composition) | Matched T4 rotary versus additive, three paired seeds and generated held-out codes and offsets | Primary novel long-offset **12.60% / 14.29%**, difference **−1.69 [−3.73, +0.34]** points. Known long **38.98% / 12.85–13.57%**. All rotary shift choices exact. |
| [SemEval frozen explicit role](LEARNING_DYNAMICS.md#ld05ld13-e124--check-frozen-role-readers-on-an-independent-native-corpus) | Supplied relation and candidates, strict both-direction exact match on 48 pairs, intact / masked / mentions only | HPG Llama **28/22/21**. Apple SmolLM3 **16/11/10**. Llama context effect **+14.58 [2.08, 29.17]** points. |
| [NVIDIA four-view cache](LEARNING_DYNAMICS.md#ld05ld13-e125--measure-four-view-prompt-sharing-on-nvidia-llama) | Paired synchronized time and incremental peak, raw bits and pooled decisions on 36 natural quartets | Expand vs full **0.897×** time, **1.474×** peak, **336/864** raw bits, **108/108** pooled parity. Expand vs repeat **0.994×**, **1.000×**, **864/864** bits. |
| [Generated delay completion from noisy answers](LEARNING_DYNAMICS.md#ld04ld05-e127--infer-a-compositional-address-from-copy-answers-under-controlled-noise) | Exact all eight unseen numerical addresses with 16 examples per known code and 15% wrong labels | Median rectangles **256/256**, additive least squares **255/256**, common categorical fallback **0/256**. |
| [SemEval fixed-token key mask](LEARNING_DYNAMICS.md#ld05ld13-e128--hide-unmarked-sentence-keys-at-fixed-token-positions) | Strict paired role EM with full access or unmarked sentence keys hidden | Llama **28/48 → 14/48**, paired drop **29.17 [16.67, 41.67]** points. Both numerical guards match **768/768** logits. |
| [Factored address schedules under answer log loss](LEARNING_DYNAMICS.md#ld01ld07-e130--compare-address-schedules-under-probability-and-log-loss) | Exact all eight novel addresses and conditional answer PPL on 96 fresh generated streams | Fixed narrow **0/96 / 24.869**, broad-to-narrow **95/96 / 2.042**, direct completion **96/96**. |
| [B4 restricted head on NVIDIA](LEARNING_DYNAMICS.md#ld00ld13-e133--test-a-two-label-projection-at-full-decoder-parity) | Same timed full prompts, last hidden-state parity, A/B logits, decisions and peak | **0.98211×** paired elapsed, **783/864** raw bits, all **108** pooled and **432** view decisions/ties unchanged. |
| [Retrosheet typed-key switches](LEARNING_DYNAMICS.md#ld06ld12ld13-e134--switch-a-real-record-key-with-named-teams-held-fixed) | Strict full reversals and distinct missing/ambiguous abstention | All frozen neural readers **0/12** strict. Exact displayed-record oracle **12/12**. No model passes development confidence calibration. |
| [Width-64 correlated address transfer](LEARNING_DYNAMICS.md#ld01ld07-e136--stress-the-address-schedule-with-width-and-correlated-distractors) | All 16 held addresses, macro exact, and conditional answer PPL | Schedule **13/48**, fixed **0/48**, exact direct **48/48**. Schedule macro **89.71%**, PPL **24.334 → 1.972**, registered combined gate misses. |
| [Retrosheet selected-line diagnostic](LEARNING_DYNAMICS.md#ld06ld12-e138--separate-exact-record-selection-from-score-comparison) | Strict exact winner change / stable outcome across matched presentations | SmolLM3 full **0/12 / 1/8**, exact selected line **0/12 / 1/8**, secondary simplified runs **6/12 / 2/8**. Same held cases. |
| [DROP literal-operand source check](LEARNING_DYNAMICS.md#ld05ld13-e139--qualify-drop-literal-yardage-operands) | Auditable native-role operand capacity | **0/64** development and **0/192** confirmation components under the frozen yardage rule. No inference. |
| [GovInfo bill edition source check](LEARNING_DYNAMICS.md#ld06ld12-e140--check-explicit-numeric-edits-in-govinfo-bill-editions) | Exact eligible changed and stable typed dollar values | **96** source editions verified. **0** changed and **7** stable under the fixed anchor rule. No inference. |
| [Virtual address normalizer](LEARNING_DYNAMICS.md#ld01ld07-e141--test-a-virtual-boundary-normalizer) | Unclipped edge held exactness, virtual minus native | IID **−1.04 [−2.60, 0.00]** points, Markov **+2.08 [−1.04, 5.73]**. Direct reference gets all 16 addresses in **48/48** per regime. |
| [NOAA NHC historical issuance](LEARNING_DYNAMICS.md#ld06ld12ld13-e143--compare-frozen-readers-on-noaa-evidence-changes) | Strict support and wind exact match, both cutoffs and input orders, changed and stable shown separately | All neural arms **0/27** changed joint and **0/27** stable support. Untouched Llama and three dot seeds **27/27** stable wind. KAM **26–27/27**; SmolLM3 **22/27**. Typed reference **27/27** joint in each class. |
| [TabFact Test-small article audit](LEARNING_DYNAMICS.md#ld13-e145--check-article-independence-in-tabfact-test-small) | Table-ID and article overlap across fixed author splits | **0** overlapping table IDs, **143** overlapping known article keys, **17** missing Test-small article bindings. Page-disjoint experiment stopped at metadata. |
| [Philadelphia Fed shared shortlist](LEARNING_DYNAMICS.md#ld06ld12ld13-e148--measure-how-many-archived-rows-a-value-actually-needs) | Exact numeric answer and supporting edition at an eight-row cap, 7,680 cutoffs | Offline value-optimal **100.00% / 7.79%**. Best possible support alone **20.00%**. Source holds 40 original rows per admitted history. |
| [Eurostat shared shortlist](LEARNING_DYNAMICS.md#ld06ld12ld13-e150--replicate-the-typed-retention-comparison-on-eurostat) | Exact number / support at cap eight, 7,680 recorded cutoffs | Offline value-optimal **99.26% / 11.97%**. Best possible support alone **20.00%**. Complete numeric recovery on **157/192** histories. |
| [DROP signed-count diagnostic](LEARNING_DYNAMICS.md#ld05ld13-e152--extract-an-unambiguous-signed-value-from-sealed-drop-outputs) | Unique signed number across the already scored continuations | Untouched **10.16%**, KAM **11.33%**, dot **15.49%**. The secondary parser abstains on multiple distinct values. |
| [Simulated arrival stress](LEARNING_DYNAMICS.md#ld06ld12ld13-e156--test-payload-retention-under-paired-arrival-delays) | Exact payload with two cutoffs on 384 archived histories | At maximum lag eight, one-clock retention scores **93.15% Fed / 92.45% Eurostat** on known values. The exact two-clock selector preserves every tested outcome. |
| [Observed ONS vintages](../../scripts/replay_inputs/ons_observed_vintages/REPLAY.md) | Exact month-level answer across two fixed six-release blocks and four series | One-clock **439/448**, 116 retained rows. Exact two-clock **448/448**, 117 retained rows. The finer all-original-prefix scope has minimum 119. |
| [Live ONS retention](../../scripts/replay_inputs/ons_live_retention/README.md) | Exact retrospective original-prefix answer under permanent discard | Birth discard **1,565/1,568**. One- and two-release quarantine **1,566/1,568** and **1,568/1,568**. Two-release policy retains or buffers 186 records at end across both blocks. |
| [Generated expert retention at fixed capacity](LEARNING_DYNAMICS.md#ld09-e003--freeze-optimizer-state-at-matched-expert-capacity) | Old-task held-out NLL change after the switch | Exact reserved top four and reserved full width **0.00000** nats. Zero old-gradient mask **+0.02423 [0.02274, 0.02594]** with old decay and **−0.00150 [−0.00164, −0.00137]** without it. The three reserved top-four arms matched all **768** new-task updates. |
| [TinyStories V2](LEARNING_DYNAMICS.md#ld01-e005--recover-the-natural-next-byte-learning-curves) | Byte NLL / perplexity / bits per byte | 30 archived seed pairs after 50M training bytes. Fixed-key KAM **0.77978 / 2.1810 / 1.1250**, widened dot **0.74267 / 2.1015 / 1.0714**. Paired NLL difference **+0.03711 [0.03394, 0.04005]**. |
| [TinyStories norm-restored Q/K](../../scripts/replay_inputs/tinystories_norm_restored_qk/README.md) | Held byte perplexity / accuracy / train labels per second | Identity **2.4404 / 71.906% / 209,156**, query-only **2.4417 / 71.839% / 190,000**, key-only **2.4259 / 71.942% / 192,552**, both **2.4282 / 72.012% / 177,995**. Three fixed seeds, 256 held stories, identical exposure. Dual gain **0.00503 [0.00223, 0.00785]** nats/byte misses the **0.01000** floor. |
| [Independent WikiText-103 byte windows](../../scripts/replay_inputs/wikitext_key_direction_replication/README.md) | Byte perplexity at fixed exposure and matched optimizer time ↓ | Identity / first-layer key shaping / all-layer key shaping **3.9963 / 4.0029 / 4.0080** at fixed exposure and **3.8795 / 3.9082 / 3.9175** at matched time. Three paired seeds, 256 held articles, 32,768 target bytes per checkpoint. Both superiority gates miss. |
| [Bundled small-language fixture](../../reports/phase6/PHASE6_TRANSFORMER_COMPARISON.md) | Loss and perplexity | The 256-token operational profile has no comparable held-out score. |
| [MQAR, variable copy, Dyck-2, reusable regime grammar](../../reports/phase2/PHASE2_RESULTS.md#five-seed-mechanism-language-screen) | Token accuracy and cross-entropy, plus sequence accuracy where recorded | Five-seed architecture tables. Separate length holdouts found 8.26% token accuracy and 0% exact sequence at copy length 80, after training on 8–64. Dyck-2 at depth 16 yielded 42.14% token accuracy and 0% valid outputs. |
| [Short copy and character smoke fixtures](../../reports/phase3/PHASE2_EVIDENCE_AUDIT.md) | Checkpoint inventory | Legacy artifacts catalogued. No common held-out score established. |
| [Mackey–Glass and NARMA, stationary and switching](../../reports/phase2/PHASE2_RESULTS.md#paired-stationary-and-switching-evidence) | Held-out MSE, with normalized error in adaptation studies | Five-seed comparisons for all four tasks. No corrected paired improvement passed the reported significance gate. |
| [Prototype switches and controlled regression](../../reports/phase4/PHASE4_FACTORIAL_REPORT.md) | Held-out MSE by task and regime | Factorial results and [transformer screen](../../reports/phase6/PHASE6_STAGE1_FULL_REPORT.md) |
| [Procedural bitemporal revision](../../reports/nonlinear_retrieval_natural/GUARDED_CURRICULUM_ORDER.md) | Exact alias and payload at unseen depth 1,024 | Guarded radial, cyclic long → shallow-first, 11 → 1,535/1,536 at equal tokens and updates |
| [Mixed-skill rotary extrapolation](LEARNING_DYNAMICS.md#the-exploratory-kam-copy-lead-fails-to-replicate) | Held-out exact copy accuracy | Five fresh fitted seed pairs, learned bank / widened decoder. At width 80 **97.79 / 96.86%**, at 112 **55.14 / 66.11%**, and at 160 **28.93 / 31.15%**. Copy delays stay within 4–19 tokens. |
| [Distant association with paired target edits](LEARNING_DYNAMICS.md#distant-mirrored-recall-survives-unevenly-in-both-readers) | Both edited prompts must return their own exact value | Learned bank / widened decoder at width 112, **95.27 / 93.91%** near, **89.57 / 89.41%** middle and **53.44 / 55.00%** far. Above-training delays in the far condition span 85–107 tokens. |
| [Paired 160-token placement sweep](LEARNING_DYNAMICS.md#ld0406-e006--localize-the-positional-retrieval-trough) | Both answer-bearing edits correct | Learned bank / widened decoder. Near **89.30 / 88.67%**, middle **60.70 / 61.56%**, far **79.30 / 81.33%**. Same 256 pairs per placement, five seeds per architecture. |
| [Inference-visible rotary position correction](LEARNING_DYNAMICS.md#ld04-e007--test-a-position-only-correction-without-evidence-labels) | Paired exact association on 512 independent test cases per placement | Final-layer 0.375× position scaling lifted 160-token middle recall to **97.66% KAM** and **97.58% widened**. The two-point lower-bound guardrail on near recall missed in both. |
| [Tail-preserving rotary confirmation](LEARNING_DYNAMICS.md#ld04-e008--confirm-tail-preserving-rotary-compression-on-fresh-widths) | Both evidence edits exact, 768 fresh pairs per placement | At the 160-token middle placement, paired recall rose **58.96 → 96.09%** for KAM and **59.87 → 94.51%** for the widened reader. Both near-preservation gates passed across six widths. At 192 far, both point estimates fell. |
| [Recurring Markov transition regimes](LEARNING_DYNAMICS.md#ld12-e018--preserve-and-reactivate-previous-regime-counts) | Expected prequential token NLL after a return | Four archived count states reduce early return loss by **0.02087** and **0.01395 nats** versus identical resets. Stationary counts keep lower immediate return loss by **0.18504–0.18692 nats**. |
| [Prequential stationary/archive backoff](LEARNING_DYNAMICS.md#ld12-e019--keep-a-stationary-forecast-alongside-the-archive) | Expected token NLL versus stationary counts, lower is better | Whole-episode loss changed **−0.03078**, **−0.03749**, and **−0.08972 nats** on recurring, drifting-return and novel panels. Early-return upper bounds cleared the **0.02** tolerance. |
| [Prequential Gaussian regression](LEARNING_DYNAMICS.md#ld12-e022--replicate-causal-backoff-on-continuous-regression) | Conditional-mean MSE, lower is better | Blend minus stationary **−0.12230** and **−0.12274** in early exact and drifting returns. On novel episodes, overall **−0.39085** versus stationary and **+0.01080** versus reset-only. Three independent test cohorts, 3,072 episodes total. |
| [Matched Gaussian and heavy-tailed regression blends](LEARNING_DYNAMICS.md#ld12-e023--compare-archive-and-reset-at-the-same-mixture-weight-rule) | Conditional-mean MSE, archived minus reset blend | Gaussian / Student-t(3) exact-return **−0.01034 / −0.00867**, drifting-return **+0.01390 / +0.01423**, novel overall **+0.00600 / +0.00726**. The joint gate missed. |
| [Matched optimizer study](LEARNING_DYNAMICS.md#ld10-e002--compare-optimizers-at-the-same-tuning-effort) | Macro held-out NLL / exact accuracy | KAM AdamW **1.34938 / 48.34%**, KAM RAdam **1.32019 / 51.62%**. Widened AdamW **1.43140 / 46.84%**, widened RAdam **1.52723 / 48.02%**. The crossed interaction missed. |
| [Causal snapshot acceptance](LEARNING_DYNAMICS.md#ld12-e024--require-agreement-with-the-recent-tail-before-restoring-a-snapshot) | Conditional-mean MSE, gated archived minus reset blend | Gaussian / Student-t(3) exact-return **−0.00813 / −0.00419**, drifting-return **+0.01117 / +0.01527**. The joint gate missed. |
| [Natural 8K MuSiQue placement](LD04_NATIVE_FLASH_PLACEMENT.md#matched-held-out-results) | Mirrored exact and pooled binary ranking | Untouched Llama Flash, far / middle / near. Strict **1/96, 0/96, 1/96** and pooled **50.00%, 53.13%, 53.13%**. The placement gate missed. |
| [Fixed-key and composed address probes](../../EXPERIMENTS.md) | Exact address and payload | Generated lookup, context and positional controls |

Generalization is the score on a specified held-out condition, such as new articles, entities, countries or sequence lengths. The linked studies report how the held-out sets were formed and how uncertainty was estimated.

## Efficiency at measured quality

On generated K1 training runs, keeping the stock expert-value addition order exactly in Triton saves **34.06–43.95%** of graph update wall time on L4 and **38.18–52.45%** on RTX PRO 6000. On each GPU, every inspected route, logit, gradient, parameter and optimizer bit agrees across eight two-seed, two-width and two-precision cells. The workload includes staging and optimizer updates. [Preregistered exactness and matched clocks](../../scripts/replay_inputs/expert_fixed_order_backward/README.md)

The separate **1,024-update** BF16 graph test stays exact across three new seeds and two context widths. The optimized K1 path saves **26.92–41.79%** versus stock K1 while taking **1.439× / 1.384×** widened dot time at 48 and 80 tokens. The isolated shape sweep is exact in **48/48** cells and reaches 10% savings in **29/48**. [Long trajectories and widened-dot control](../../scripts/replay_inputs/expert_fixed_order_long/README.md) · [Operator shape and traffic census](../../scripts/replay_inputs/expert_operator_shape_sweep/README.md)

On two GPUs, a frozen shape-only policy keeps the original gather and dispatches the exact fixed-order adjoint at four qualified shapes. In a generated 96-call operator mix, throughput rises **71.9% on L4** and **62.7% on RTX PRO 6000** at 50% eligibility. At 25% eligibility, the gains are **31.3% / 32.4%**. All 66 operator cells per device preserve the stock bits. [Aggregate, p95 and scope](../../scripts/replay_inputs/expert_static_shape_dispatch/README.md)

On two new L4 profiles of the complete generated optimizer, fixed K1 takes **1.488× / 1.431×** widened-dot wall time at 48 / 80 tokens. In separate traces its fixed expert folds add **266 / 459 µs** and the sort/search category adds **137 / 143 µs** of device activity. [Matched training clocks and trace scope](../../scripts/replay_inputs/expert_full_optimizer_profile/README.md)

A tiled integer route pack preserves every forward and backward bit in **16/16** L4 cells. At the two matched-training route sizes, its eager operator time falls **39.0–46.1% / 31.0–48.7%** versus the stable int64 path. The timed operator includes packing, allocation, gather and adjoint. [Matched timing by shape and concentration](../../scripts/replay_inputs/expert_tiled_route_packing/README.md)

Exact zero-cotangent omission at the last bank preserves the audited L4 trajectory and saves **7.68–10.26%** of full optimizer wall time versus fixed. Both masking options miss the every-cell **10%** gate. Last-only remains **0.449–0.609 ms/update** behind widened dot. [Paired training clocks and memory](../../scripts/replay_inputs/expert_zero_cotangent_graph/README.md)

On joint causal prefix regression, mean late development nMSE is **0.7389** for static KAM, **0.9884** for adaptive KAM, **0.7842** for static dot and **1.0422** for adaptive dot. Both adaptive arms worsen relative to their static controls in **5/5** seeds. Both held domains stay closed. [Four-arm learning curves, error and matched L4 fit](../../scripts/replay_inputs/joint_prefix_ridge_development/README.md)

On two separate 384-episode generated tapes, calibration selects infinite ridge for both frozen adaptive checkpoints and the raw scalar basis. At that choice, new assessment late nMSE is **0.92858** for KAM and **0.96778** for dot versus **0.70893 / 0.75662** for their separately fitted static counterparts. True teacher features retain ridge 0.25 and improve from **0.56479 to 0.15225** relative to their own prior. The known-feature donor-label control raises error to **1.17188**. [Exact replay, donor controls and paired intervals](../../scripts/replay_inputs/frozen_prefix_ridge_diagnostic/README.md)

Full-optimizer L4 timing preserves exact K1 state for both route-packing strategies. Tiled packing saves **5.65–10.28%** against stable int64. Indexed terminal-position selection saves **6.29–10.38%** against stable int64 and **2.25–4.27%** against the last-bank zero sentinel. Neither meets its complete speed gate, and both remain slower than widened dot. [Tiled full graph](../../scripts/replay_inputs/expert_tiled_optimizer_graph/README.md) · [Indexed terminal graph](../../scripts/replay_inputs/expert_terminal_position_graph/README.md)

Composing tiled earlier routing with the indexed final bank saves **13.71–16.64%** against stable int64 and **41.26–50.40%** against stock KAM. It preserves every audited optimizer bit. At width 80, the composition improves over indexing alone by **3.36–3.49%**, below the registered 5% floor. The full update takes **21.2–24.3%** more time than widened dot across both widths and seeds. [Paired clocks, p95, memory and exactness](../../scripts/replay_inputs/expert_combined_optimizer_graph/README.md)

On RTX PRO 6000 the exact composition saves **22.98–27.30%** against stable int64 and **7.42–9.19%** against indexing alone. All of its within-KAM speed gates pass on both widths. Widened dot improves more on this GPU, leaving a **30.4–39.7%** wall-time gap. Each device has its own exact stock reference and the same generated tapes. [Cross-device clocks and exactness](../../scripts/replay_inputs/expert_combined_optimizer_rtx/README.md)

Fresh profiler-free complete optimizer runs preserve all audited bits. Composition saves **11.75–16.48% on L4** and **23.51–27.91% on RTX PRO 6000** against stable KAM, with remaining widened-dot gaps of **21.31–24.25% / 29.70–39.57%**. Both device trace canaries miss reliable graph-node and staging-copy attribution. The separate varying-loss-mask implementation is exact on L4 and peaks at **3.75%** savings including device descriptor work, under its 10% target. [Fresh timing and trace limits](../../scripts/replay_inputs/expert_cross_device_observability/README.md) · [Varying-mask comparison](../../scripts/replay_inputs/expert_variable_loss_mask/README.md)

The separate six-arm contextual Q/K and persistent-bank study finishes all **30** matched generated fits. At width 48 first-alias accuracy averages **65.90–66.39%** across the six arms, versus a 75% gate. Mean strict equality ranges from **0.16% to 2.24%**, versus 35%. Zero paired seeds qualify and the designated held comparison stays closed. [All development curves and timing](../../scripts/replay_inputs/contextual_qk_bank_development/README.md)

On the same generated development cases, supplying the original operands as attention addresses changes strict equality from **0.009% with the sham to 72.51% with the true locations** at width 48. The paired change is **+72.50 [41.94, 96.07] points** over five seeds. All native replays are exact before the intervention, and all neutral shadows pass their bounds. The correct addresses come from the fixture. [True and matched sham interventions](../../scripts/replay_inputs/contextual_operand_access/README.md)

On probe-unseen directions, supervised reconstruction of the signed teacher coordinates from the frozen 32-dimensional pre-head states gives mean R² **0.0450 for KAM** and **0.0169 for dot**. Both fitted families miss the joint reconstruction and truly causal prefix-adaptation gate. The exact teacher-feature oracle reduces mean late nMSE from **0.63327 to 0.15907**. [Matched supervised diagnostic](../../scripts/replay_inputs/frozen_teacher_feature_recovery/README.md)

### Official SciFact rationale metrics

Use the same BM25 sentence selector for each frozen reader on the full 300-claim official development set and the historical fused top-four abstract pool. KAM and dot average three matched checkpoints. The original author grader and an independent implementation agree on all 168 metrics across both selectors and all readers. [All P/R/F1 rows, paired intervals and replay](../../scripts/replay_inputs/scifact_standard_rationale/README.md)

| Reader | Abstract label F1 | Abstract label and rationale F1 | Sentence selection F1 | Sentence selection and label F1 |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 41.76 | 32.57 | 21.46 | 15.63 |
| KAM | 40.78 | 31.88 | 21.22 | 15.10 |
| Dot | 40.69 | 31.90 | 21.18 | 15.19 |

The primary KAM–dot sentence-plus-label difference is **−0.087 F1 points [−0.835, +0.762]**. Returning the first three sentences gives **4.75 / 4.44 / 4.43** in the same row order. These values describe historical stance outputs with two shared blind sentence selectors.

| Workload | Efficiency metric | Quality check |
| --- | --- | --- |
| [TabFact repeated table context](../../scripts/replay_inputs/tabfact_shared_table_prefix/README.md), RTX PRO 6000 and 48 held tables | One cache per table **141.72 ms**, recomputed at the same cut **245.19 ms**. Paired **42.30% [36.80%, 44.00%]** reduction at the same incremental peak. | All **6,096** measured logit values match bit for bit at the same cut. Ordinary full prefill has **92/1,524** paired pooled differences and lower incremental allocation. |
| [TabFact guarded full prefill](../../scripts/replay_inputs/tabfact_guarded_full/README.md), RTX PRO 6000 and 48 new tables | Avoids **32.02%** of full batch replays. Paired timing reduction **−9.99% [−21.23%, +4.59%]** and incremental peak **53.98%** higher than full. | **0/1,185** pooled differences with the guard versus **120/1,185** from plain reuse. The speed gate misses. |
| [TabFact calibrated one-view fallback](../../scripts/replay_inputs/tabfact_order_calibration/README.md), 164 held table components | Untouched/KAM/dot save **0.34% / 1.61% / 4.54%** of views. All seven checkpoints miss the **20%** work target. | Pooled accuracy changes **−0.09 / −0.03 / +0.03** points across the three arms. View counts and output agreement were measured without latency. |
| [Generated live archival indexing](../../scripts/replay_inputs/live_payload_index/README.md), ARM64 and one EPYC core | 65,536 rows, 4,096 releases, scan → Fenwick **180.253 → 3.589 ms ARM64** and **900.500 → 11.956 ms EPYC**. | Every measured first-witness vector matches. At 4,096 rows and 32 releases, a full scan is faster on both CPUs. |
| [Generated physical sequence compaction](../../scripts/replay_inputs/lambada_compaction_drift_trace/README.md), RTX PRO 6000 | The fixed numerical admission check stops the native timing trial. | **18/18** generated traces first differ at layer 0 K projection. Forcing SDPA Math leaves that difference. Same-shape repeats are bit-exact. |
| [Mixed-skill training](LEARNING_DYNAMICS.md#both-training-loops-speed-up-and-a-training-time-gap-remains), L4 | Learned bank checked eager **3.575 ms** and graph **2.351 ms** per update. Widened decoder eager **2.393 ms** and graph **1.110 ms**. | Bitwise-equal held-out log probabilities across each architecture’s execution paths. Three matched seeds. |
| [Prequential count replay](LEARNING_DYNAMICS.md#ld12-e021--fuse-the-exact-prequential-replay), single-thread arm64 | Fused **95.1–98.2 ms** versus staged **142.1–153.7 ms** for 1,024 × 352, with **22 versus 66 MiB** of live full forecast buffers | All alarm and reactivation decisions identical. Forecast error at most **6.66 × 10⁻¹⁶**. |
| [Process-isolated graph training](LEARNING_DYNAMICS.md#ld00-e005--locate-the-largest-operator-difference), L4 | KAM **2.122×** widened decoder wall time. Capture-or-loop allocated peaks **95.22 / 88.69 MiB**, steady graph replay **58.33 / 58.32 MiB**. | All six eager/graph held-out probability comparisons bitwise equal. |
| [Exact prequential replay on AMD EPYC](LEARNING_DYNAMICS.md#the-cpu-replay-gain-transfers-to-amd-epyc), single thread | Fused **138.3–141.9 ms** versus staged **205.9–210.4 ms** at batch 1,024. | Identical input tokens, alarms and reactivations. Forecast error at most **6.66 × 10⁻¹⁶**. |
| [Isolated value read and backward](LEARNING_DYNAMICS.md#isolated-eager-value-read-timing), L4 | Advanced indexing **0.237–3.515 ms**, flat indexed read **0.085–0.105 ms**, scatter–matmul **0.077–0.098 ms** per eager iteration. | Same fixed routes and cotangents. Relative error ≤ **3.06 × 10⁻⁴** across both precision settings. |
| [Full paired graph training](LEARNING_DYNAMICS.md#paired-graph-training), L4 | Native advanced **2.538–2.817 ms/update**, flat indexed **1.436–1.448**, scatter–matmul **1.343–1.354**, full FP32 matmul precision | **2 / 0** alternative choice changes over **12,288** cases, respectively. Both exceeded the **0.001** maximum log-probability change gate. |
| [Fused Gaussian archive forecasts](LEARNING_DYNAMICS.md#ld12-e025--fuse-the-gaussian-archive-forecasts-at-the-same-decisions), ARM64 CPU | **13.5 → 4.5 MiB** of live FP64 forecast buffers at batch 1,024. Full-batch wall time changed by **−6.1 to +5.5 ms** for dense fusion. | Every observed forecast, alarm and reactivation matched in all nine cases. |
| [Fused Gaussian archive forecasts on AMD EPYC](LEARNING_DYNAMICS.md#cross-cpu-replay-of-identical-observations), single thread | **2.17–3.89%** faster than staged at batch 1,024 and **8.5–13.8%** faster at batches 1 and 32. | Bitwise staged/fused forecast parity on EPYC. Same alarm and reactivation decisions on ARM64 and EPYC for all nine cases. |
| [Matched TinyStories training](LEARNING_DYNAMICS.md#ld00ld01-e006--time-the-original-tinystories-architectures-on-the-same-l4), L4 | Fixed-key KAM / widened dot **8,870 / 203,707 labels/s** and **316 / 373 MiB** peak allocated. | Same byte windows at 128-byte context. Three paired device runs. Separate fresh quality fits are queued. |
| [TinyStories on-demand routing statistics](LEARNING_DYNAMICS.md#ld00-e009--isolate-the-historical-tinystories-router-overhead), L4 | Eager → on request, **8,303 → 184,226 labels/s** and **316.04 → 338.23 MiB** peak allocated. | Bitwise-equal routes and log probabilities after 56 training updates. One seed and a training-only probe. |
| [TinyShakespeare residual-branch fitting](LEARNING_DYNAMICS.md#ld06-e010--test-whether-native-text-benefits-from-learned-support-assignment), two CPU threads | Top-four KAM / local MLP **456,822 / 531,997 labels/s**. | Median optimizer-only throughput across five paired fits at equal branch parameter count and labeled exposure. |
| [Explicit routing diagnostics](LEARNING_DYNAMICS.md#ld00-e012--batch-exact-distinct-counts-for-explicit-routing-diagnostics), single-thread ARM64 | Per-row → batched distinct count, **9.581 → 0.157 ms** at 3,072 × 4 and **25.219 → 0.327 ms** at 8,192 × 4. | Every returned diagnostic agreed in 816 CPU fixtures. Timing covers explicit diagnostic calls. |
| [Explicit routing diagnostics](LEARNING_DYNAMICS.md#ld00-e012--batch-exact-distinct-counts-for-explicit-routing-diagnostics), L4 | Per-row → batched, **115.58 → 0.45 ms** at 3,072 × 4 and **307.32 → 0.41 ms** at 8,192 × 4. | All 306 full diagnostic dictionaries agreed. The timing includes transfer of the summary scalars to the host. |
| [Grouped diagnostic transfers](LEARNING_DYNAMICS.md#ld00-e013--group-explicit-diagnostic-transfers-to-the-host), L4 | **0.3605 → 0.3304 ms** at 3,072 × four and **0.3685 → 0.3398 ms** at 8,192 × four. | All 366 L4 diagnostic dictionaries agreed. Both paths use batched distinct counting. |
| [Guarded 64-score top four](LEARNING_DYNAMICS.md#ld00-e014--test-a-guarded-top-four-selector-in-the-small-decoder), ARM64 | Generated single-thread fit saved **7.1–8.9%** across three seeds. The guarded selector missed the two-thread timing gate. | Exact generated routes, logits, gradients and optimizer state. The timing covers a shared CPU host. |
| [Guarded 64-score top four](LEARNING_DYNAMICS.md#independent-amd-epyc-replication), EPYC | Guarded serial saved **8.0–11.0%** at one thread and was **0.2–5.8%** slower at two. The two-thread precomputed-index control saved **16.0–19.7%**. | Four fresh generated seeds. All 1,216 stepwise and 288 timed final state checks matched. |
| [Two-worker guarded top four](LEARNING_DYNAMICS.md#ld00-e015--test-two-worker-guarded-selection-under-a-fixed-cpu-allocation), EPYC | **4.57–8.87%** median savings versus native across four generated fits. One seed cleared the full speed gate. | Exact operator, route, logit, gradient, model and optimizer comparisons. |
| [Bounded exact byte-memory lookup](LEARNING_DYNAMICS.md#ld00-e016--speed-up-exact-key-lookup-in-the-bounded-byte-store), EPYC and ARM64 | **53.53–56.64%** lower event time on independent EPYC generated checks. **39.97–47.97%** lower on local signed fit/development replay. | At 131 slots with the same serialized state. Generated timing includes a read after every write. The signed replay includes one read after each 132-write history. |
| [Guarded radial inference](../../reports/nonlinear_retrieval_natural/GUARDED_FP32_SDPA.md), L4, depth 1,024 | Eager → fused FP32 plus crop, **39.28 → 1.79 ms** per measured batch | Tested hard decisions matched across L4, RTX PRO 6000 and B200 |
| [HotpotQA full requests](../../reports/nonlinear_retrieval_natural/FULLWIKI_SENTENCE_THROUGHPUT.md#confirmation-on-800-different-requests), L4 | Single FP32 → eight requests with FP16 sentence encoding, **10.61 → 19.83 requests/s** | Support, answer EM and joint flags matched on all 800 |
| [Radial training](../../reports/nonlinear_retrieval_natural/RADIAL_CURRICULUM_CAPTURE.md), B200, 19,200 updates | Eager → CUDA Graph, **159.38 → 30.04 s** excluding setup | Complete optimizer trajectories matched under tested deterministic settings |

Latency p50 and p95 describe typical and tail requests. Throughput measures completed requests or processed tokens per second. Compare at the same workload, hardware, context length and quality target. [Serving and training details](RESULTS.md)

### Grounded generation and cached-decoder checkpoint

The frozen clean MuSiQue 8K free-generation panel showed higher protected intact exact match with endpoint supervision, from **4.63% to 15.74%**, and lower edited rejection, from **82.41% to 48.15%**. Correct on both versions moved from **0.93% to 2.78%** and missed the primary gate. The same clean pairs at 1K gave 30.56 → 33.33% intact EM. [Generation transfer](CANDIDATE_FREE_DELETION.md#matched-hpg-results) · [Compact transfer](CANDIDATE_FREE_COMPACT.md#hpg-readout)

Three-seed explicit paired answerability training reached **58.89%** rank on the 8K late exact-deletion holdout, below the 60% gate and the **62.22%** pointwise arm. On the more distant MuSiQue retrieval panel, blind BM25 insertion moved head coverage from **7.04% to 65.39%** and mirrored accuracy from **57.29% to 55.73%**. Annotated 100% coverage also scored 55.73%. [Matched paired training](PAIRED_SUFFICIENCY_LOSS.md#matched-hpg-results) · [Blind block insertion](BLIND_BLOCK_HYBRID.md#matched-hpg-results)

The protected decode cache reproduced **67.1 million** layer output values with fixed BF16 projected inputs in the integrated diagnostic. Full incremental evaluation changed **7.04%** of protected head-by-tile route memberships. [Cache attribution](DECODE_LAYER_ATTRIBUTION.md#hpg-attribution)

At 4×8K, supplying the full-reference routes reduced protected decode maximum absolute logit drift from **4.875 to 1.28125** and confident mismatches from **4 to 1**, with **940/952** exact token decisions. The controlled variant still missed the original fidelity gate. [Route replay](DECODE_ROUTE_REPLAY.md#hpg-result)

Across 36,928 head-query rows with a changed protected cache route, fixed-input attention probability moved **0.61% at the median** and **5.61% at p95**, with a **92.62%** maximum. Every measured value shift lay within the machine-checked norm bound. [Support-change distribution](DECODE_SUPPORT_OVERLAP.md#hpg-fixed-projection-results)

A conditioned second retrieval step increased four-passage all-support recovery on the 116 native pools from **7.76% to 24.14%** [+9.65, +23.68 points]. Both first hops recovered rose from **12.07% to 33.62%**. Three-hop all-support recovery reached 5.17%. [Fixed-budget conditioned picker](CONDITIONED_NATIVE_RETRIEVAL.md#held-out-result)

Direct answer-and-abstention supervision on disjoint data raised 8K protected both-version exact correctness on the clean MuSiQue deletions from **1.85% to 7.41%** versus no auxiliary gradient [0.98, 10.78-point gain]. Answer-only gave **0.00%** joint correctness. The balanced objective missed its intact EM guardrail versus answer-only, **25.93% versus 39.81%**. Protected 8K PG-19 perplexity moved from **11.8713 to 11.9236**. [Full matched generation comparison](ANSWER_ABSTENTION_FIT.md#held-out-matched-hpg-results)

Despite raising complete four-passage support coverage from 7.76% to 24.14%, conditioned retrieval left native 1K protected joint generation at **7.76%** versus blind BM25, with a paired difference of **0.00 points [−3.64, +3.60]**. The first-four control scored 1.44% and the annotated four-passage condition scored 17.53% with the same checkpoints. [Matched compact generation](CONDITIONED_COMPACT_READING.md#matched-hpg-generation-result)

Blind BM25 improved native 1K protected joint correctness over first-four by **6.32 points [2.34, 10.67]**. With all annotated supports present in the selected intact contexts, joint correctness reached **17.53%**, with intact exact match **27.30%**. [Four-passage compact comparison](COMPACT_RETRIEVE_READ.md#matched-protected-hpg-generation)

On the 116 native MuSiQue pairs at 8K, protected balanced generation reached **3.45% joint**, versus **1.72%** without auxiliary loss and **0.00%** with answer-only. It missed the native transfer gate. The balanced fit rejected **83.62%** of incomplete contexts and **78.16%** of intact contexts. [Matched native free generation](NATIVE_GENERATION_TRANSFER.md#protected-hpg-results)

On the same native data, a linear classifier on frozen 8K response states gave **58.91%** protected within-pair rank versus **54.17%** for the first abstention token, a **+4.74-point [−0.69, 10.03]** change that missed the primary criterion. The corresponding Flash rank was **77.30%** versus **71.84%**. [Frozen-state probe](FROZEN_SUFFIX_PROBE.md#matched-hpg-results)

A fixed abstention cutoff calibrated on 48 separate pairs raised native intact EM from **6.32% to 12.64%** and reduced incomplete rejection from **83.62% to 0.57%**. Joint accuracy fell from **3.45% to 0.00%**. The exact retrospective common-cutoff ceiling was **4.89% joint**. [Frozen cutoff and formal ceiling](ABSTENTION_THRESHOLD_DECODING.md#held-out-hpg-results)

Both annotated 1K and original 8K protected prompts retained every intact candidate witness on all 116 pairs. The 1K annotated version scored **27.30% vs 6.32%** intact EM and **17.53% vs 3.45%** joint exact. Context length, distractors and placement vary together. [Matched witness audit](NATIVE_DISPLAYED_WITNESSES.md#held-out-native-replay)

On matched full 8K MuSiQue with balanced-supervision checkpoints, Flash reached **20.11%** intact EM and **6.90%** joint. Protected reached **6.32%** and **3.45%**. The intact EM advantage was **13.79 points [7.14, 21.02]** and the joint interval crossed zero. [Complete paired native readers](NATIVE_GENERATION_TRANSFER.md#completed-paired-flash-comparison)

With all annotated supports at 1K, protected versus Flash intact EM was **27.30% vs 41.09%**, and joint exact was **17.53% vs 20.98%**. In a separate 58-question 3-hop diagnostic preserving the same exact token multisets and terminal placement, semantic chain order scored **33.91%** protected intact EM versus **38.51%** after swapping its first two supports. [Full native compact result](COMPACT_RETRIEVE_READ.md#completed-flash-comparison) · [Matched order result](COMPACT_BRIDGE_ORDER.md#matched-hpg-results)

With identical native candidate and question tokens, adding 7,168 earlier active reference tokens reduced protected intact EM from **27.30% to 11.78%** and Flash from **41.09% to 36.78%**. The matched excess protected loss was **11.21 points [4.68, 18.04]**. Protected joint exact fell from **17.53% to 8.62%**. [Exact fixed-evidence length control](COMPACT_WIDTH_PADDING.md#matched-hpg-results)

The 32-query response Flash window increased padded 8K intact EM **11.78% → 23.56%** and joint exact **8.62% → 13.22%**. On original 20-passage inputs intact EM improved **6.32% → 11.78%**. On matched padded B4 first tokens the paired median was **+0.36%** latency versus protected and **−8.30%** versus full Flash, with equal 3.64 GiB incremental peak. [Fixed response-window evaluation](RESPONSE_TAIL_FLASH.md#completed-matched-hpg-results)

On the first response query of 64 matched intact cases, protected dense-reference support mass fell **11.36% → 6.73%** after adding the long prefix, and **76.73% → 65.16%** of it survived the selected block mask. Flash dense-reference support mass moved **10.50% → 8.58%**. [Layer and head comparison](COMPACT_PREFIX_MASS.md#precision-corrected-hpg-trace)

The 32- and 256-query Flash windows preserved **50.63 billion** earlier BF16 hidden-value comparisons exactly across three checkpoints, two layouts and 32 Llama layers. Both interventions changed the first-response vocabulary logits. [Device prefix parity](RESPONSE_WINDOW_DEVICE_PARITY.md#completed-hpg-parity-audit)

The **256-query Flash** window raised padded 8K MuSiQue intact EM from **23.56% to 31.90%** versus 32 queries, an **8.33-point [2.63, 14.81]** gain for **0.64%** more paired first-token time. On 23 independent PG-19 books, 8K perplexity was **11.924 protected, 11.879 with 32 queries, 11.588 with 256, and 10.526 with full Flash**. [Four-way matched curve and book results](RESPONSE_WINDOW_WIDTH_AND_LANGUAGE.md#completed-matched-hpg-results)

On separate 8K HotpotQA with the same balanced-generation checkpoints, the 32-query Flash tail raised mirrored accuracy **67.19% → 71.35%** [+0.65, +7.81 points] and missed the +5-point threshold. The 256-query tail gave **71.22%**, with full Flash **76.69%**. Both-order correctness fell with either tail before calibration. [Linked and unlinked transfer results](RESPONSE_WINDOW_HOTPOT_TRANSFER.md#completed-8k-hotpotqa-comparison)

A label-free A/B offset fitted on **128 separate HotpotQA questions** raised the 256-query window's both-order accuracy on the frozen 256-question test from **12.24% to 39.71%** [+23.83, +31.25 points]. Calibrated protected reached **39.19%**, 32 queries **37.63%**, and full Flash **51.04%**. Mirrored accuracy was unchanged in all four readers. [Held-out calibration and linked strata](RESPONSE_WINDOW_ANSWER_ORDER.md#held-out-calibration-result)

On the original 20-passage MuSiQue input, the 256-query Flash window reached **16.09% intact EM and 6.61% joint**, versus **6.32% and 3.45% protected**. Its **4.31-point [−0.28, 8.85]** intact increment over 32 queries missed the locked criterion. First-token latency was **7.63% below full Flash** by paired median. [Native full-list confirmation](RESPONSE_WINDOW_WIDTH_AND_LANGUAGE.md#completed-native-full-list-confirmation)

### QASPER native open-answer reading

All four readers scored **384 frozen papers** with three balanced-generation Llama-3 8B adapters. Supported F1 uses 256 papers and exact abstention uses 128 native unanswerable papers. The first-token timings use warmed HPG batches of four.

| Reader | Supported F1 | Native exact abstention | Supported false abstention | First-token p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Protected | 14.60 | 71.88% | 47.40% | 1,021 / 1,527 ms |
| 32-query Flash | 28.54 | 60.94% | 24.22% | 1,028 / 1,535 ms |
| 256-query Flash | 29.66 | 59.38% | 22.79% | 1,030 / 1,543 ms |
| Full Flash | 29.47 | 61.46% | 20.96% | 1,082 / 1,679 ms |

The 256-query window gained **15.05 F1 points [12.21, 18.07]** over protected and lost **12.50 points [7.29, 17.97]** of native abstention. It missed the abstention guardrail and its **4.83%** paired first-token savings versus full Flash fell just short of 5%. The 32-query window saved **5.12%** and its F1 interval versus full Flash spanned zero. [Full results, generation timing, and paired receipts](QASPER_OPEN_ANSWER_WINDOW.md#completed-matched-hpg-results)

### QASPER abstention calibration on fresh papers

An independently selected first-token cutoff was evaluated on 160 new papers with the same three checkpoints. Supported F1 uses 126 papers and exact native abstention uses 34.

| Reader | Supported F1 | Correct native abstention | Supported false abstention |
| --- | ---: | ---: | ---: |
| Protected | 18.14 | 63.73% | 41.53% |
| 32-query Flash | 29.23 | 58.82% | 22.22% |
| 32-query Flash with locked cutoff | 28.46 | 60.78% | 25.93% |
| Full Flash | 30.92 | 50.00% | 18.52% |

The cutoff recovered **1.96 points [0.00, 4.90]** of native abstention and lost **0.77 F1 points [0.28, 1.47]**. Native recovery missed the five-point target. Even the retrospective sweep recovered **zero** additional correct abstentions at zero supported F1 loss and at most **3.92 points** within a two-point F1 loss. [Frozen cutoff and complete HPG result](QASPER_ABSTENTION_CALIBRATION.md#fresh-paper-results)

Exact replay of the same HPG outcomes gives a **3.03-point F1 minimum** for one shared deterministic cutoff to reach the five-point abstention target. A shared cutoff mixture costs **1.51 F1 points in hindsight and in expectation**. Separate cutoffs selected on disjoint development papers recovered **3.92 points [0.98, 7.84]** for **0.81 F1 points** in exploratory test replay. [Exact bounds, Lean proof, and trade-off figure](QASPER_ABSTENTION_FRONTIER.md)

### QASPER evidence sufficiency on fresh papers

The 112-paper test used three frozen checkpoints, 96 supported answers, 16 native unanswerable papers, and 44 matched evidence-edit pairs.

| Reader | Supported F1 | Native abstention | First decision p50 / p95 |
| --- | ---: | ---: | ---: |
| Protected | 13.73 | 56.25% | 1,175 / 1,635 ms |
| 32-query Flash | 28.86 | 68.75% | 1,184 / 1,647 ms |
| 32-query + joint probe | 28.86 | 68.75% | 1,182 / 1,649 ms |
| Full Flash | 30.28 | 64.58% | 1,258 / 1,824 ms |

The joint probe selected no override on disjoint calibration. On fresh paired edits, it ranked removal above sham **51.52% [38.64%, 64.39%]** versus **70.08% [60.23%, 79.55%]** for the original margin. The independently calibrated blend gained **8.33 abstention points [0.00, 18.75]** over ordinary 32-query Flash and lost **1.60 supported F1 points [0.25, 3.52]**. It missed the two confidence guardrails. [Full results, timing, interventions, and receipts](QASPER_EVIDENCE_SUFFICIENCY.md#fresh-test-results-on-hipergator)

The development-selected paired-only follow-up reached **67.42% [56.82%, 77.27%]** evidence direction, **15.91 points [6.82, 25.76]** above the joint probe and within the paired uncertainty of the original margin. Its locked operating point was no override. [Paired-only study and test frontier](QASPER_EVIDENCE_SUFFICIENCY.md#paired-only-test-readout)

On the same four-request batch layout, a native-only abstention oracle could save **4.23%** of synchronous decode rounds. The locked blend saves **3.51%** in replay, compared with **11.26%** of individual request steps. [Exact batch step analysis](QASPER_EVIDENCE_SUFFICIENCY.md#how-much-batch-work-can-early-abstention-save)

### SQuAD 2.0 exact-length transfer slice

On 80 matched paragraphs across 34 articles, ordinary 32-query Flash reached **83.60 supported F1**, **70.42% supported EM**, and **49.58% native abstention**. The QASPER-locked shared margin reached **83.18 F1**, **70.00% EM**, and **53.33% native abstention**. It ranked answerability at **89.79% [84.23%, 94.77%]** by equal-weight article means. The paired-only score reached **75.65% [67.65%, 83.50%]**. [Controlled transfer, all policies, and GPU receipts](SQUAD_LENGTH_MATCHED_TRANSFER.md#hipergator-results)

On 74 of those matched pairs with a fixed 8K prompt width, moving the same target toward the question improved original-margin ordering by **12.34 points [3.43, 21.57]** with the 32-query window and **10.87 [1.96, 19.85]** with full Flash. The 32-query reader reduced median first-decision time by **9.6–9.8%** across the two positions. [Matched relocation at 1K, 4K, and 8K](SQUAD_CONTEXT_DEPTH.md#hipergator-results)

### Natural Questions full-context answerability

On 96 independently matched 2K–8K pairs, ordinary 32-query Flash scored **64.25 supported F1**, **49.65% supported EM**, and **68.40% native abstention**, at **916 ms** median first-decision time for four requests. Its original margin ranked answerability at **85.24% [79.34%, 90.62%]**, versus **71.88%** for the joint probe, **67.71%** for the paired-only probe, and **61.46%** for the label-free BM25 control. Disjoint in-domain calibration recovered one extra native outcome across 288 checkpoint–article presentations at zero supported F1 loss. The QASPER blend cutoff recovered **3.82 native points [1.74, 5.90]** at a **1.74-point supported F1 cost [0.35, 3.47]**. [Full test, depth strata, and receipts](NQ_FULL_CONTEXT_ANSWERABILITY.md#full-context-hipergator-test-results)

On 24 audited witness-removal pairs, the learned paired-only direction was **54.17%** under the 32-query window and **69.44%** under full Flash. The exploratory matched difference was **+15.28 points [4.17, 27.78]** for full Flash. [Equal-length witness and sham comparisons](NQ_FULL_CONTEXT_ANSWERABILITY.md#paired-removal-of-annotated-witnesses)

The same test questions with empty articles gave **68.75%** answerability ordering. Subtracting that question-only score from the full margin reduced ordering by **8.51 points [3.65, 13.72]**. The empty-article pass took **58.4 ms** median for four requests. [Fixed prior ablation](NQ_FULL_CONTEXT_ANSWERABILITY.md#do-the-questions-alone-reveal-answerability)

On **56 independent Natural Questions articles**, the QASPER-trained 4,096-coordinate probe ranked evidence removal above sham on **82.14%** of 32-query outcomes on RTX PRO 6000 and **79.17%** on L4. The gains over the 32-coordinate probe were **22.62 points [10.71, 34.52]** and **19.05 points [7.74, 30.36]**, respectively. It also exceeded the original first-token margin on both devices. These are evidence-edit results on the same articles across devices. Native abstention and generated answer quality were outside this test. [Transfer gates, full-Flash results, and receipts](NQ_WIDE_PROBE_CONFIRMATION.md#hipergator-transfer-results)

With both heads fixed at **512 features**, distributing them across four layer depths changed 32-query evidence-edit ordering by **+0.76 points [−4.55, 6.06]** on QASPER and **+5.36 [−1.19, 12.50]** on Natural Questions. Both missed the registered gate. Distributed scores were **81.82%** and **84.52%**. [Matched-width layer comparison](MULTILAYER_EVIDENCE_PROBE.md#held-out-hipergator-results)

The final-eight-state swap after layer 16 transported **1.035 [0.622, 1.493]** of a **1.060-logit** Natural Questions edit effect, compared with **0.495 [0.231, 0.799]** of **0.802** for QASPER. This scope is a paired evidence-edit intervention. [State swap and exact controls](EVIDENCE_STATE_SWAPS.md#hipergator-results)

At the same causal dot budget, moving dense queries from alternating layers to the middle band changed evidence-edit ordering by **+0.76 points [−9.85, 11.74]** on QASPER and **+4.17 [−7.74, 16.07]** on Natural Questions. Both primary gates missed. Middle-band prefill p50 was **1,114 ms** and **872 ms**, compared with **1,186 ms** and **915 ms** for full Flash. [All layer allocations and readouts](MATCHED_LAYER_WINDOWS.md#matched-hpg-results)

With a cutoff locked on **100 disjoint calibration pairs**, the wider probe recovered **one of 288** native outcomes on the **96-pair test**. Correct native abstention reached **64.24%** versus **63.89%** for ordinary 32-query Flash, a **+0.35 point [0.00, 1.04]** change. Supported F1 was **67.85** versus **68.55**, a **−0.69 point [−1.74, 0.00]** change. The probe met the supported F1 guardrail and missed the native recovery gates. [Frozen cutoff, held-out metrics, and depth bands](NQ_NATIVE_CAPACITY.md#frozen-native-test-results)

On the recorded native test, the exact shared-cutoff frontier required **4.17 supported F1 points** for the wider probe to recover at least five native abstention points. Its best gain within two F1 points was **2.78 native points**. Allowing separate hindsight cutoffs reduced the required F1 cost to **1.04 points**, but separate cutoffs selected on calibration recovered only in one checkpoint and lost **2.66 F1 points** on test. [Exact threshold analysis](NQ_NATIVE_CAPACITY.md#why-native-ordering-gave-little-safe-recovery)

On 48 independently held full articles, moving the exact annotated witness from the front to the end changed supported F1 by **−3.50 points** under the 32-query reader and **−3.23** under full Flash. The paired interaction was **−0.27 points [−7.88, 7.00]**, missing the prespecified recovery criterion. [Matched relocation and latency](NQ_WITNESS_RELOCATION.md#hipergator-answer-results)

Question-only BM25 selected a 512-token window containing an accepted answer string on **68.75%** of the 48 development articles, versus **35.21%** expected under uniform selection. It covered the full annotated witness on **39.58%**, with a **1.5 ms** median CPU ranking time. This is a localization result. The fresh blind relocation comparison measures generated answer F1 and EM separately. [Development localization and independent protocol](NQ_LEXICAL_LOCALIZATION.md)

The locked blind move on **48 independent articles** raised supported F1 from **61.04 to 67.70** versus original-layout tail 32 (**+6.66 points [1.16, 12.66]**). Supported EM rose from **44.44% to 54.86%** and false abstention fell from **18.75% to 15.28%**. The gain over the uniform move was **+5.11 points [−0.53, 11.24]**. B4 generation p50 was **6.45 s** including retrieval and relocation, versus **6.40 s** for the original tail-32 layout and **6.65 s** for original-layout full Flash. [Independent answer quality, latency and GPU receipts](NQ_LEXICAL_LOCALIZATION.md#hipergator-blind-relocation-results)

On **288 QASPER papers**, preserving the article order and copying the BM25 span changed F1 by **+0.74 points [−1.13, 2.60]** versus a uniform copy and **−1.54 [−3.34, 0.25]** versus the original layout. Correct native abstention fell **3.47 points**. All 288 audited outputs and first logits matched the uncached reference. [Copy and move comparison](QASPER_BLIND_LAYOUT_TRANSFER.md#results-with-the-original-order-preserved)

On **64 further matched supported/native pairs**, the same BM25 move changed supported F1 from **67.23 to 66.03** (**−1.20 points [−7.97, 5.90]**) and native abstention from **62.50% to 61.98%**. Both gates missed. After equal weighting of the two length bands, the effect versus the original layout declined by **8.85 points [1.12, 16.83]** between cohorts. [Native replication and cohort analysis](NQ_LEXICAL_LOCALIZATION.md#replication-with-native-unanswerable-questions)

The unchanged 512-token rule on **384 QASPER papers** reduced supported F1 from **28.54 to 20.50**, **−8.03 points [−10.20, −5.96]**, and raised native abstention from **60.94% to 67.97%**. Supported false abstention rose from **24.22% to 40.23%**. A uniform same-size move also reduced supported F1 by **6.19 points**. All **384** audited outputs matched the respective uncached references. [Scientific cross-domain transfer](QASPER_BLIND_LAYOUT_TRANSFER.md#hipergator-results)

In a separate 36-article mechanism test with original token order and exactly matched attention work, dense witness anchors scored **62.98 F1** versus **63.91** for answer-free anchors (**−0.93 points [−2.78, 0.00]**). Tail 96 reached **70.01 F1** versus **64.83** for tail 32, a paired **+5.18 points [−0.66, 12.71]**. [Controlled token positions and latency](NQ_POSITION_ANCHORS.md#hipergator-result)

On **64 matched Natural Questions pairs**, adding the remaining question rows gained **1.81 F1 points [−2.64, 6.82]** over adding the same number of adjacent body rows. It scored **70.26 F1** and **65.63% native abstention** versus **67.23** and **62.50%** for tail 32. The primary F1 gate missed and the native guardrail passed. [Question coverage and matched work](NQ_QUESTION_WINDOW.md#hipergator-results)

Dropping the direct dense attention edges to the annotated witness in all layers suppressed the original evidence response by **0.917 logits [0.554, 1.331]** on QASPER and **1.411 [0.831, 2.010]** on Natural Questions compared with deleting the same number of placebo edges. Early-layer removal had a larger effect in both. Both controlled gates passed. [Causal edge removal and parity](EVIDENCE_DIRECT_ACCESS.md#matched-edge-removal-results)

At a fixed **2,048-key** budget, lexical selection beat the position control by **0.223 logits [−0.246, 0.740]** on QASPER and **0.456 [0.063, 0.865]** on Natural Questions. Complete witness coverage was **54.55%/62.50%** versus **31.82%/33.93%**. QASPER missed the shared gate and whole-reader prefill latency showed no clear saving. [Fixed-layout lexical and oracle controls](LEXICAL_DENSE_KEYS.md#fixed-budget-results)

On **440 distinct LongBench v2 sources**, shared KV with near-tie full replay reproduced all observed Flash choices, at **508 / 2,253 ms** p50 / p95 versus **1,758 / 1,763 ms** for batched Flash. A copied suffix check changed choice sets on **9 sources** and raised p95 to **2,284 ms**. [Independent cache transfer and memory](LONGBENCH_V2_CACHE_PARITY.md#held-out-decision-parity-and-latency)

On **32 reserved GovReport reports**, 4K-to-8K aligned prefill reuse matched **2,220,040 token losses per checkpoint** and reduced paired median scoring time by **22.24–23.29%** across untouched Flash and two live adapters. Peak allocation stayed essentially unchanged. [Aligned reuse on HPG](GOVREPORT_ALIGNED_PREFILL.md#exact-scoring-on-the-32-reserved-reports)

### Full-width capture for cached decoding

The cached pilot reproduced every first-decision logit. Under teacher-forced SQuAD responses, the 32-query reader matched all **132 of 132** active top-one decisions across 4K and 8K. Full Flash matched **128 of 129**, with its sole disagreement at 8K below the reference confidence threshold. That 8K Flash cell missed the common fidelity gate. [Numerical pilot](RESPONSE_WINDOW_CACHE_FIDELITY.md#hipergator-pilot)

On an HPG L4, the static ragged KV buffer reproduced all 12 single-layer gathered Flash comparisons bitwise. Including both reference gathers, the one-layer read fell from **541.76 to 126.45 µs at 4K** and **1,243.78 to 426.62 µs at 8K**. These are component times. [Device protocol and receipts](RESPONSE_WINDOW_CACHE_FIDELITY.md#hpg-l4-device-results)

The full-model L4 static cache matched the gathered cache on **48 of 48** QASPER responses and saved **3.25% [1.40%, 4.13%]** of paired generation time. It matched the uncached 32-query reader on **47 of 48** responses, with all first-decision logits bitwise equal. Batch generation p50 fell from **101.61 to 6.26 seconds** versus uncached, and the exact-output gate failed. [Full-model metrics and fidelity](RESPONSE_WINDOW_CACHE_FIDELITY.md#l4-generation-result)

On a separate 16-paper QASPER panel, the one-pass verified cache matched **48 of 48** uncached responses and all first-decision logits. On L4, batch generation p50 was **9.50 s** with verification and **69.88 s** uncached, an **85.22% [75.67%, 88.50%]** paired median reduction. The exact-output and speed gates passed. All proposals already matched, so zero batches needed repair. [Verified generation, peak memory, and receipts](RESPONSE_WINDOW_CACHE_FIDELITY.md#one-pass-verified-generation-on-hipergator)

On the original divergent L4 batch, the cache reproduced the fifth-token mismatch. Suffix repair raised exact agreement from **3/4 to 4/4** with bitwise-identical first logits. The repaired batch took **88.74 s** versus **102.87 s** uncached. [Targeted replay and runtime breakdown](RESPONSE_WINDOW_CACHE_FIDELITY.md#original-divergent-batch-and-suffix-repair)

The same divergent batch passed a **cached second proposal**, at **18.18 s** versus **88.91 s** with uncached suffix repair and **103.14 s** uncached. The second verification accepted all four outputs. Separately, the unverified RTX cache matched **94/96** ragged QASPER responses and **143/144** at each of 4K and 8K on SQuAD. [Cached retry pilot](RESPONSE_WINDOW_CACHE_FIDELITY.md#cached-retry-after-a-rejected-proposal) · [RTX fidelity](RESPONSE_WINDOW_CACHE_FIDELITY.md#rtx-pro-6000-cache-fidelity)

On **64 additional QASPER papers at 4K–8K**, verified cached retry matched **192/192** uncached outputs and all first logits. It repaired all five rejected batches without uncached fallback. On RTX PRO 6000, generation p50/p95 was **3.29/4.86 s** versus **3.28/20.52 s** with ordinary suffix repair and **29.41/39.55 s** uncached. Paired median time savings versus uncached were **90.19% [89.85%, 90.41%]**. Peak allocated memory p50 was **6.46 GiB** above the loaded model for either repair path and **3.07 GiB** uncached. [Long-context fidelity and timing](RESPONSE_WINDOW_CACHE_FIDELITY.md#exact-4k8k-generation-on-64-qasper-papers)

On **48 Natural Questions pairs**, both verified tail 32 and verified full Flash matched **288/288** responses, versus **286/288** for each conventional cache. The verified hybrid saved **2.82% [1.24%, 4.75%]** paired median time versus verified full Flash and was **80.86% slower** than ordinary cached full Flash. Supported F1 was **67.48** versus **68.20**, with a paired difference of **−0.71 points [−6.71, 4.35]**. The verified hybrid missed the speed and F1 noninferiority gates. [Matched serving baselines and quality](NQ_CACHED_FLASH_COMPARISON.md#hipergator-results)

The first measured cache drift appeared at the layer-zero key projection in three reproduced rejections and one accepted batch. Refreshing the true prefix restored one L4 decision, while the two RTX differences remained even with forced true layer inputs. [Targeted layer replay](RESPONSE_WINDOW_CACHE_FIDELITY.md#where-the-numerical-paths-first-diverge)

On real Llama states from QASPER and Natural Questions, the fully bounded INT8 retained-mass check certified **58.97%** and **64.11%** of rows that truly retained at least 95% of their mass. It strictly certified only **3.75%** and **3.89%** of exact top-four sets. These results use FP64 reconstruction and interval validation on sampled GPU states. [Two-corpus certificate audit](QUANTIZED_MASS_CERTIFICATE.md#real-state-audit-on-two-corpora)

On eight frozen QASPER papers, a fused INT8 certificate with quantization and route construction took **267–458 µs** on RTX PRO 6000 and **1,401–2,293 µs** on L4. Flash with packing took **165–375 µs** and **618–1,401 µs** on those devices. The certificate gave zero false acceptances on 49,152 audited rows and certified **6.88–16.89%** of all rows at 95% retained mass. The timing covers a certificate before value reads or fallback. [Matched hardware timings](QUANTIZED_MASS_CERTIFICATE.md#fused-int8-timing-on-hipergator)

On **786,432 query-head rows per corpus**, the best half-width coordinate scan certified **0.24%** of true 95%-mass QASPER rows and **0.42%** on Natural Questions. Estimated physical-tile score work fell only **1.48%** and **1.16%**. Both implementation gates missed. [Partial-score audit](QUANTIZED_MASS_CERTIFICATE.md#partial-score-results-on-real-llama-states)

### Position-preserving masked prefill

On generated LAMBADA carriers, compact BF16 prefill with restricted intermediate reductions changes **9/270** greedy decisions versus stock original-width prefill. Maximum absolute word NLL change is **0.27442** nats. The complete reader misses the fidelity gate before whole-reader timing. [Generated quality gate](../../scripts/replay_inputs/lambada_compaction_reduction_gate/README.md)

All three fixed projection variants match their respective cross-width BF16 outputs in **27/27** fixture cases on RTX PRO 6000. Compact fused single-reduction and four-part projection take **88.90–89.03 µs** and **101.48–101.65 µs** versus **65.47–65.67 µs** for original-width stock. The independent L4 compact fused path takes **480.77–493.76 µs** versus **315.14–323.14 µs** for original-width stock. These measurements cover layer-zero Q/K/V. [RTX projection timing](../../scripts/replay_inputs/lambada_fixed_partition_projection/README.md) · [L4 replication](../../scripts/replay_inputs/lambada_fixed_order_projection_l4/README.md) · [Stock CUDA dispatch trace](../../scripts/replay_inputs/lambada_vendor_projection_dispatch/README.md)

An explicit cuBLASLt descriptor preserved every generated K4096 by N1024 BF16 projection bit across M160 and two M256 layouts. With that one shared descriptor, exact compact versus exact original-prefix timing was **11.67 versus 16.35 µs**. The independent stock defaults disagree and fail timing admission. This establishes an isolated layout opportunity against the same admitted descriptor. [Exact generated algorithm search](../../scripts/replay_inputs/lambada_vendor_shared_projection/README.md)

At fused output width **N6144**, the exact shared descriptor takes **61.20 / 61.21 µs** compact / wider prefix. The independent compact and wider shifted defaults take **61.21 / 145.00 µs**, with both defaults exact. At this generated shape the measured advantage comes from descriptor selection. No whole-model latency is measured here. [Wider projection study](../../scripts/replay_inputs/lambada_vendor_shared_projection/README.md#fused-output-width-n6144)

The independent L4 N1024 search returns **6/14** exact configurations. With its own fixed descriptor, compact versus wider prefix takes **27.75 / 52.02 µs**, a paired **1.876×** ratio with **12/12** favorable timing blocks. The independently selected defaults fail fidelity. [Same-device exact and timing replication](../../scripts/replay_inputs/lambada_vendor_shared_projection_l4/README.md)

With real frozen Llama layer-zero weights on generated carriers, fused width-40 Q/K/V takes **61.80–61.86 µs**, versus **59.72–59.79 µs** for compact stock. Its visible outputs match across widths within the fused path and differ from stock. The method misses the generated stock-replacement gate. [Matched checkpoint and runtime](../../scripts/replay_inputs/lambada_vendor_llama_qkv/README.md)

On generated L4 optimizer inputs in the key-only TinyStories model, Inductor lowers median warm host time by **6.33%**. Forward and backward BF16 scores change, and the resulting weights differ after eight updates. Including the first compilation projects **54.86 s** versus **50.19 s** eager at 4,883 updates. [Compiler timing and failed fidelity gate](../../scripts/replay_inputs/tinystories_key_crossover_compile/README.md#generated-compiler-benchmark)

On L4, capturing forward, loss and backward and leaving AdamW eager preserves all checked trajectory bits on the generated TinyStories tape. Paired median host savings are **5.97%** identity and **4.91%** key-only, with the latter just below the **5%** gate. [Matched graph timing and exact-state audit](../../scripts/replay_inputs/tinystories_partial_cuda_graph/README.md) A separate RTX PRO 6000 replication preserves the same inspected bits and saves **36.40% / 40.26%** for identity / key-only. Both clear the local time gate. [RTX timing and cross-device scope](../../scripts/replay_inputs/tinystories_partial_cuda_graph_rtx/README.md)

## Controlled binding diagnostics

On generated complete-quartet binding, raw affine dot recovered **1,536/1,536** groups with cues split across query and key, and **0/1,536** with both cues on either side. Placing SiLU on the side with both cues recovered all corresponding groups. Affine cosine also recovered all key-side groups. At fixed affine cosine weights, its fresh key-normalization comparison scored **3,072/3,072** versus **0/3,072** when the candidate key denominators were shared. The frozen text-encoder comparison still gives below **0.2%** strict controlled binding across fitted heads. [Generated results and replay](LEARNING_DYNAMICS.md#ld05ld10-e072--move-the-required-product-cues-between-query-and-key) · [Natural-encoder comparison](NONLINEAR_QK_EVIDENCE_BINDING.md#five-seed-hipergator-results)

On unseen generated magnitude combinations, the quadratic query leads the matched same-odd SiLU query by **4.16 [2.68, 5.66] points** in held log-update accuracy area when both factors are in the query. At the endpoint the strict counts are **1,147/1,152** for quadratic, **1,130/1,152** for SiLU, and **0/1,152** for affine. All reach **1,152/1,152** under split-factor dot scoring. The study uses 36 fits and six matched seeds. [Learning curves, frozen protocol and checked algebra](../../scripts/replay_inputs/query_curvature_learning_dynamics/README.md)

The generated checkpoint replay finds head interaction RMS **6.90** for fitted SiLU and **18.82** using the quadratic map on the same weights. All fitted unit contrasts retained the intended finite sign. In a separate native HotpotQA replay, removing curvature changed **52/4,608** final-query head shortlists at update 64 and **79/4,608** at update 256. Strict whole-reader retrieval changed +0.17 and −0.52 points on that reused panel. [Generated curvature geometry](../../scripts/replay_inputs/query_curvature_learning_dynamics/SHIFT_CURVATURE.md) · [Native shortlist replay](LIVE_TOKEN_EVEN_ROUTE.md)

At the late HotpotQA final query, a local restoration of evidence weight qualified in both orders and at least two fits for **1/192** development families (**0/96** linked, **1/96** unlinked). The required 48 families were unavailable at this site. The aggregate records representation-level feasibility before any new answer scoring. [Exact thresholds, fit counts and figure](../../scripts/replay_inputs/live_token_even_route/JOINT_OPPORTUNITY_RESULT.md)

Across the four archived HotpotQA ages, both linear and SiLU put the measured evidence into the top four about **3.3 points** less often at update 256 than at 64. At the final update, both-order retrieval is **68.06% SiLU** and **67.71% linear**, a paired **+0.35 [−0.52, +1.39]** points on 192 reused development questions. [Paired trajectories and both link strata](../../scripts/replay_inputs/live_token_forward_geometry/DEVELOPMENT_RESULT.md)

On 138 reused HotpotQA families with a same-article null, exact pre-shortlist evidence rank improves **49.59% → 49.95%** for linear and **49.56% → 49.90%** for SiLU. The SiLU-minus-linear change is **−0.023 [−0.060, +0.013] points**. The 2Wiki source scan qualifies 148 exclusively unlinked and 19 exclusively linked novel-source components before the final fit-exposure check. These 2Wiki counts contain no model results. [Archived rank and native selections](../../scripts/replay_inputs/live_token_forward_geometry/DEVELOPMENT_NULL_RESULT.md) · [2Wiki capacity](../../scripts/replay_inputs/live_token_forward_geometry/TWOWIKI_RENDER_RESULT.md)

On **148 held unlinked 2Wiki families**, native Llama evidence rank at adapter layer 23 improves **+2.06 points** with linear and **+2.02** with SiLU. Across the 16 sites the paired nonlinear difference is **−0.028 [−0.067, +0.012] points**, and both arms reach **339/444** strict fit–family outcomes. The full-space profiles merge at shorter normalized distances in both arms. The **19 linked families** are reported separately. [Rank maps, topology and paired intervals](../../scripts/replay_inputs/live_token_native_head_geometry/RESULT.md)

On those same held 2Wiki families, the executed layer-31 writes diverge across the linear and SiLU adapters. On 148 unlinked questions, matched-arm CKA drops **0.856 → 0.531** and the SiLU write moves **0.745 baseline-distance units less [−0.793, −0.697]** across the measured checkpoints. All **8,016** native views reproduce raw stock score and selection words. [Executed writes, geometry, and verification](../../scripts/replay_inputs/live_token_native_write_geometry/RESULT.md)

In the native layer-31 crossover on the same **148 unlinked 2Wiki calibration families**, exchanging linear and SiLU writes changes the symmetric gold-margin effect from **+0.000352** to **+0.001408** logits. The late-minus-early effect is **+0.001056 [−0.002745, +0.004856] logits**, with paired strict recovery change **+0.113 [−0.676, +0.901] points**. All **4,008** stock and **96** physical swap or restoration predictions match exactly. [Native terminal intervention and Lean proofs](../../scripts/replay_inputs/live_token_terminal_write_cross/RESULT.md)

For the same native layer-31 comparison, only **0.02375% [0.02113%, 0.02662%]** of the squared SiLU–linear write gap at update 256 projects onto the frozen A/B answer direction after option-order averaging. Removing that direction changes final matched-arm CKA from **0.530520 to 0.530441**. The projection reproduces all 4,008 archived crossed numerator differences with maximum error **5.56 × 10⁻¹⁶**. [Readout-aligned geometry and Lean checks](../../scripts/replay_inputs/live_token_terminal_readout_geometry/RESULT.md)

On generated pairs sharing features with different clause assignments, a 270-parameter covariance scorer improves strict accuracy on unseen clause lengths by **17.88 [17.54, 18.22] points** across the first three label budgets, with **12/12** positive fits. At the last budget, the two learners reach **99.97% covariance / 92.76% contextual self-attention**, or **+7.21 [6.87, 7.55] points**. The task labels follow a rank-one covariance rule. [Seen and unseen learning curves](../../scripts/replay_inputs/clause_length_transfer/RESULT.md)

On a fresh twelve-seed generated comparison in the same covariance function class, training the factor banks leads by **10.32 [10.08, 10.56] points** over a retrained frozen dictionary and **4.89 [4.65, 5.13]** over a direct matrix across the first three label budgets. At 8,192 labels, both alternatives meet the terminal −2-point bound at the selected learning rate. [Matched parameterization controls](../../scripts/replay_inputs/clause_covariance_parameterization/RESULT.md)

A checkpoint-only comparison of the same generated covariance models measures **5.482** teacher enrichment with trained factors, **1.049** with frozen factors and **1.000** for a direct matrix at 512 distinct labels. The paired difference is **+4.434 [4.197, 4.645]**, positive in all 12 fits. This expresses sensitivity to the known teacher relative to isotropic Euclidean parameter changes in the saved coordinates. Both 288-checkpoint replays agree byte for byte. [Methods and figure](../../scripts/replay_inputs/clause_checkpoint_tangent/RESULT.md)

The subsequent training replay reproduces **144 checkpoint files** byte for byte in each of two archives. From 128 to 512 labels the raw-gradient prediction and actual AdamW matrix update have mean cosine **0.734** with learned factors, **0.474** with frozen factors and **0.670** for the direct matrix. The local differential evaluated on the actual parameter step reaches **0.9998** for learned factors. This is a generated-training measurement. [Deterministic replay and figure](../../scripts/replay_inputs/clause_checkpoint_tangent/adamw_replay/RESULT.md)

A causal training fork from the same 128-label model and optimizer state measures **+10.81 [10.45, 11.16] points** from allowing factor direction updates at 512 labels, and **+9.40 [9.05, 9.76]** from direction-only versus norm-only. Both are simultaneous 95% intervals, positive in all 12 fixed fits on 36,864 fresh generated families. This concerns acquisition under the four fixed update policies. [Factor-direction intervention](../../scripts/replay_inputs/clause_checkpoint_tangent/factor_direction_fork/RESULT.md)

On the same generated covariance function class with 12 fresh paired seeds, a certified direct ridge fit leads the trained-factor AdamW fit by **9.26 [9.10, 9.41] points** in strict unseen-length accuracy across the first three label budgets and **0.47 [0.31, 0.62]** at 8,192 labels. At 128 labels, ridge, direct AdamW and trained factors score **98.24%, 70.10% and 73.93%**. All see the same labeled families. Ridge can revisit its prefix and uses a different penalty and optimizer. [Certified fit, loss curves and paired intervals](../../scripts/replay_inputs/clause_covariance_convex_fit/RESULT.md)

Keeping the nominal corruption count near one third, random flips preserve the signed covariance direction in all 12 fits at each generated label budget. Largest-gap flips reverse it in all 12. At 2,048 labels the two flip sets carry **33.26%** and **58.81%** of total teacher gap, respectively. After the same nonnegative clean calibration, held direct ridge accuracy is **100.00%** clean, **93.87%** with random flips and **49.91%** with largest-gap flips. Every learned direction under largest-gap flips falls back to stock. These are generated-source results with a known teacher and descriptive clean held scores. [Projection audit and held loss](../../scripts/replay_inputs/clause_moment_corruption/RESULT.md)

On 148 independent unlinked 2Wiki components, the SiLU-minus-linear change in within-article evidence rank is **−0.028 [−0.067,+0.012] points**, excluding the registered +0.25-point gain. Both finish at **76.35%** strict two-order accuracy. Nineteen linked components are reported separately. [All checkpoint ranks, shortlists and answers](../../scripts/replay_inputs/live_token_forward_geometry/TWOWIKI_NATIVE_RESULT.md)

In the three paired four-age adapter trajectories, about **96.50% linear / 96.58% SiLU** of the squared normalized whole-value map movement at updates 192–256 lies outside the first two checkpoints’ plane. The registered SiLU-minus-linear difference in outside-plane length is **+0.00000394**, against a +0.05 target, and one fit has a negative contrast. This is an exact checkpoint diagnostic with no new answer or retrieval score. [Late shape analysis](../../scripts/replay_inputs/live_operator_shape/RESULT.md)

On the independent unlinked 2Wiki panel, **6/148** families expose both the evidence and a same-article comparison in the native final-query shortlist across all required states and all three fits. **0/148** fully match the represented value-withdrawal geometry, below the **39/148** gate. The answer head stayed disabled. [Physical opportunity funnel](../../scripts/replay_inputs/native_write_opportunity/RESULT.md)

On 52 Natural Questions development articles, removing the witness lowers the supplied answer's mean log likelihood relative to a same-article sham by **1.609 [1.266, 1.987] nats per token** with the paired top-four adapters and **1.780 [1.355, 2.237]** with untouched Llama. Both comparisons are positive on 52/52 articles. At the earlier question position only **11/52** support matched donor edits across all 12 states, below the required 24. No donor-edited answer scores were collected. [Natural Questions score and physical gate](../../scripts/replay_inputs/nq_upstream_development/RESULT.md)

The separate centered Natural Questions design has **20/52** articles with matched norms and radial components across all states, and **0/52** that also preserve direction and midpoint. Among 594 evaluable cells, the mean worst-direction cosine is **0.419** against the required **0.95**. This is a physical geometry result. [Centered matching result and Lean proofs](../../scripts/replay_inputs/nq_centered_tangent/RESULT.md)

At the same upper dose the BF16 outgoing grid excludes all **2,376** tested signed directions, even allowing every finite BF16 row. The largest certified cosine ceiling is **0.93096**, below **0.95**, and every article has at least one certified failure. [Finite-precision direction bound](../../scripts/replay_inputs/nq_tangent_lattice/RESULT.md)

On the same development cohort, a signed direction trained on other article families and fits gives **−0.393 [−0.521, −0.300] cosine units** of evidence specificity, below the +0.05 target. Four transferred directions nevertheless retain **82.18% evidence / 80.99% editorial** squared energy at update 256. [Matched signed and unsigned geometry](../../scripts/replay_inputs/nq_shared_evidence/RESULT.md)

At the same development source's SiLU update 256, crossed native swaps at the last question token give **+0.00322 [+0.00002,+0.00642] nats per token** for the pre-add residual and **−0.00030 [−0.00350,+0.00290]** for the adapter write. Both simultaneous intervals are inside **±0.05** despite **+1.593** stock sensitivity to witness removal. [Crossed native component result](../../scripts/replay_inputs/nq_component_cube/RESULT.md)

On **52 Natural Questions development articles**, the post-block-16 witness span transports **+0.906 [0.660, 1.152] nats per answer token**. The equal-width editorial span gives **−0.065 [−0.113, −0.025]** pointwise. Witness minus editorial is **+0.971 [0.725, 1.217]** with a simultaneous interval. All **312** embedding union swaps reproduce the opposite prompt's likelihood vector exactly. The tested checkpoint is SiLU update 256 across three fits. [Source-span intervention](../../scripts/replay_inputs/nq_source_span_transport/RESULT.md) · [Matched independent protocol](../../scripts/replay_inputs/nq_source_span_confirm/PROTOCOL.md)

The source qualification for the independent comparison found **110** eligible 2K–4K families and **139** eligible 4K–8K families after matching against known earlier roles. This clears the fixed minimum of 56 in both bands for 16 engineering articles and 96 confirmation articles. [Source census and exact receipt](../../scripts/replay_inputs/nq_source_span_confirm/EXECUTION.md)

The **96-article confirmation** reproduces source-specific evidence transport after block 16. The focal SiLU-256 witness moves **+0.790 [0.595, 0.986]** nats per answer token and witness minus editorial is **+0.806 [0.611, 1.002]**, both simultaneous. The late specificity gain is **+0.00099 [−0.19441, +0.19638]** and the learning interaction is **+0.00075 [−0.19464, +0.19615]** with the same registered intervals. Both architecture contrasts remain inconclusive. All **2,304** confirmation embedding-union likelihood checks reproduce the opposite host exactly. [Fresh paired results and controls](../../scripts/replay_inputs/nq_source_span_confirm/RESULT.md)

On the same 96 articles, **untouched Llama** passes the secondary witness-transport and specificity gates after block 16. Its witness effect is **+0.829 [0.624, 1.033]** and its witness-minus-editorial effect is **+0.845 [0.641, 1.050]**, in nats per supplied answer token with simultaneous 95% intervals. Fitted-minus-base witness and specificity differences average **−0.038 to −0.040** across the two arms. Their intervals leave practical gains, losses and equivalence unresolved. [Matched base result](../../scripts/replay_inputs/nq_base_source_span/RESULT.md) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-base-source-span)

At the block-16 witness rows, the crossed transplant allocates **+0.791 [0.597, 0.986]** nats per supplied answer token to the pre-add residual and **−0.00086 [−0.19528, +0.19356]** to the local SiLU adapter write across the three focal fits. Witness-minus-editorial specificity favors the residual by **+0.808 [0.613, 1.002]**. The residual clears its material gate and the adapter's intervals leave its practical effect unresolved. Median native witness displacements are **10.430** and **0.459** RMS L2 per row. [Crossed source components](../../scripts/replay_inputs/nq_source_span_component/RESULT.md) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-crossed-source-components)

At matched edit sizes on 16 Natural Questions development articles, the late adapter's SiLU-minus-linear evidence specificity is **−0.00527 [−0.01381, +0.00193]** nats per supplied answer token at the larger dose and **+0.00012 [−0.00745, +0.00778]** at the smaller dose. The larger targets have per-fit medians 0.144–0.187 RMS row L2. On the same captures, full residual medians are 10.477–10.508. The uncertainty is descriptive and pointwise. [Matched-dose replay and figure](../../scripts/replay_inputs/nq_matched_dose_behavior_development/RESULT.md)

In a common untouched Llama reader on 15 admitted Natural Questions development articles, replacing the update-64 donor direction with update 256 changes evidence specificity by **+0.00101 [−0.00406, +0.00607]** nats per answer token. Increasing the edit size changes it by **+0.00245 [−0.00261, +0.00752]**. The full and larger matched-size native residual controls reach +0.89918 and +0.03206. Both pass, and all four registered adapter contrasts are within the ±0.05 practical equivalence interval. [Matched direction-by-size result](../../scripts/replay_inputs/nq_untouched_recipient_age/RESULT.md)

On the 16 engineering articles, the common reader's native antisymmetric residual-minus-adapter specificity is **+0.03438 [0.01415, 0.05460]** nats per answer token, and its frozen FP32 derivative predicts **+0.03345 [0.01386, 0.05303]**. The case-level squared-error gain over zero is +0.002166 [−0.000025, +0.004357], so the prespecified full gate misses despite calibrated controls and a close mean prediction. [Frozen-suffix gradient and finite-score comparison](../../scripts/replay_inputs/frozen_suffix_reader_metric/RESULT.md)

The separate matched-dose geometry check clears **7/16** engineering articles across all three fits under its original FP32 interpolation, below the **12/16** floor. The first failure in every failed article–fit is exact endpoint reconstruction. All **3,040** remaining target selections meet their local geometric checks. The trial measures represented dose feasibility without answer scores. [Exact figures](../../scripts/replay_inputs/nq_source_matched_dose/RESULT.md) · [Registered endpoint-preserving reread](../../scripts/replay_inputs/nq_source_matched_dose_blend/PROTOCOL.md)

A distinct source-only QuAC audit finds zero repeats with identical full native histories across dialogues and **707** components under the complete prefix before the earlier target. **671** use adjacent targets. That narrows the common-history manipulation for a prospective key–value association test. Token masks, historical article overlap and semantic adequacy still gate evaluation. [Published source counts](../../scripts/replay_inputs/quac_complete_prefix/RESULT.md)

The registered two-ledger QuAC history screen retains **386/707** components and **128** originally selected first-two-turn pairs. Of those 128, **61** meet the earlier strong geometry rule and **67** form its complement. This clears the source floor and gives capacity for the planned balanced semantic review. Source meaning and reader competence remain unmeasured. [Named-history counts and scope](../../scripts/replay_inputs/quac_named_lineage/RESULT.md)

A separate WikiSQL development source screen finds **27** same-table, one-literal singleton pairs among **458** fixed E641 winners, over its **24**-component engineering-design floor. Both SQL engines verify distinct one-row answers. The two native questions explicitly mention their own discriminating literal, and each answer cell is unique in the selected column. There are **15** matching question shells after literal substitution. Token alignment, source separation and reader competence remain separate checks. [Singleton source result](../../scripts/replay_inputs/wikisql_singleton_association/RESULT.md)

The separately sealed publisher-train WikiSQL count retains **143** exact singleton pairs from **2,390** original-priority winners. History matching excludes **1,020** training components under the complete development footprint and checked earlier test table IDs. **73** of the qualifying pairs have the same question shell after replacing their respective filter literal. The **48**-component source gate passes. No role is assigned and no model is evaluated. [Publisher-train capacity](../../scripts/replay_inputs/wikisql_train_singleton_source/RESULT.md)

The fixed Llama tokenizer admits **85/143** WikiSQL pairs to the exact payload-swap layout, including **46/73** matched shells and **39/70** other pairs. In those layouts all changed tokens stay inside the two selected answer cells, with identical source row-end positions and both mirrored choice orders. The **72**-component technical floor passes. [Token-geometry result](../../scripts/replay_inputs/wikisql_singleton_reader_geometry/RESULT.md) · [Blinded frozen-reader design](../../scripts/replay_inputs/wikisql_singleton_reader_stock/PROTOCOL.md)

On a generated exact-replica task with **12 paired fits**, distinct top-four with mean exponential mass gives **100.00%** strict clone-twin accuracy at update 16, versus **42.33%** for physical top-four and **0.00%** for sum grouping. All three reach **100.00%** by update 256. Both simultaneous terminal contrasts are **0.00 [0.00, 0.00] points**. Mean grouping has zero paired prediction divergence and identical age-64 AdamW updates when only exact copy counts change. [Matched learning and mechanism](../../scripts/replay_inputs/distinct_source_topk/RESULT.md)

A structural audit of the final SiLU checkpoint on **167** 2Wiki families places the exact selected-duplicate ceiling at **0 of 64,128 slots**, with no fourth/fifth ties in **16,032** head rows. This audit bounds the mechanism measured in the generated replica trial. [Matched native audit](../../scripts/replay_inputs/twowiki_native_duplicate_ceiling/RESULT.md)

On **138** HotpotQA development families, the fraction of eight evidence-score neighbors preserved rises from about **70%** to **93%** in the two matched query arms. The randomized reference is **5.86%**. The adjusted SiLU-minus-linear contrast is **+0.064 points**, with mixed directions in the three fits and 140/256 matching subsample directions. [Four-checkpoint neighborhood result](../../scripts/replay_inputs/hotpot_neighbor_recurrence/RESULT.md)

Over the same four HotpotQA checkpoints, late RMS score-profile motion is **0.00881–0.00909 AUC units** across six fit-arm pairs. After a single scale is fit on 69 families, relative held distance residuals are **1.23–1.40%** on the other 69 across both fold directions. All six pairs satisfy the prespecified approximate geometry criterion and the material movement threshold. [Absolute motion and held distance test](../../scripts/replay_inputs/hotpot_neighbor_recurrence/metric_strain/RESULT.md)

On the independent **148 unlinked 2Wiki families**, adjustment for randomized neighbor correspondence gives **+25.33** points of late-minus-early neighbor retention for linear and **+24.79** for SiLU. Every fit and all 256 paired subsets support the shared increase. The **−0.53 points** SiLU-minus-linear comparison is descriptive. [Independent geometry replication](../../scripts/replay_inputs/twowiki_neighbor_replication/RESULT.md)

On the same independent 2Wiki families, late RMS movement is **0.00958–0.01031 AUC units** while relative held distance residual is **1.22–1.63%** after one scale fitted on a disjoint half. Every fixed model-and-fit cell meets the same approximate similarity gate as HotpotQA. [Independent metric transfer](../../scripts/replay_inputs/twowiki_neighbor_replication/metric_strain/RESULT.md)

On the same **138 HotpotQA** and **148 unlinked 2Wiki** families, finite connected-component geometry also stabilizes. Across the four source-and-query means, normalized component-count drift falls from **2.48–2.84%** to **0.83–0.98%**. The RMS change in the threshold at which named pairs connect falls from **0.00972–0.01100** to **0.00218–0.00278** in AUC distance units. The late interval improves over the first in all **24** fixed fit-and-fold cells for both measures. The descriptive late RMS comparison favors SiLU on HotpotQA and linear on 2Wiki. [Held component geometry and exact audit](../../scripts/replay_inputs/profile_component_stability/RESULT.md)

A held 32-dimensional alignment tests whether the small late profile drift follows a common orthogonal map after the previously measured shift and scale. A rotation trained on the reciprocal fold increases held squared error in all **24** late cells, averaging **+10.12%** on HotpotQA and **+12.21%** on 2Wiki. Applying the other arm’s map increases error by **+12.10%** and **+13.38%**. True correspondences still beat all 256 within-stratum shuffled maps in each of the 72 comparisons. The reference with unchanged coordinate directions gives the lower held error. [Matched maps and figure](../../scripts/replay_inputs/profile_coordinate_alignment/RESULT.md)

The exact residual decomposition explains all **48** late alignment errors after the identity shift and scale. Same-arm and opposite-arm corrections have a positive inner product with the identity residual in every cell. Their full magnitude still raises squared error in all 48, and the retrospective break-even fractions range **0.399–0.868**. On individual families the full same-arm move helps 268/828 HotpotQA and 258/888 2Wiki family views. These fractions describe archived predictions under a straight chord. [Exact signed terms and checked identities](../../scripts/replay_inputs/profile_coordinate_alignment/residual_cost/RESULT.md)

Leaving out the recipient fit and learning every forecast parameter on HotpotQA yields **−0.261% [−0.520%, −0.001%]** relative held squared-error reduction for the quarter chord and **−0.270% [−0.529%, −0.010%]** for its orthogonal projection across 148 2Wiki families. Both simultaneous intervals exclude the frozen +1% gain. The full map increases held error by **8.467%**, and the matched-length shuffled-direction confidence interval spans zero. This tests transfer of annotated score profiles, with source and fit held out from forecasting. [Results and exact source barrier](../../scripts/replay_inputs/profile_donor_only_forecast/RESULT.md)

An annotation-conditioned forecast fits on **138 HotpotQA** families and tests late mirrored answer-margin movement on **148 unlinked 2Wiki** families. Adding earlier labelled connection settling reduces held squared error by **0.572% [−0.282%, +1.439%]**, with positive changes in two of three fixed fits. The interval excludes the registered **+2%** improvement. Gold-minus-null shortlist prediction changes **−0.317% [−1.134%, +0.499%]** and absolute letter preference **+0.031% [−0.060%, +0.123%]**. Fixed prediction functions see the later 2Wiki targets only after locking. [Matched prediction and conditioning](../../scripts/replay_inputs/profile_stability_behavior/RESULT.md)

Event-role source capacity in MAVEN-Arg meets both registered gates with **83** qualifying overlap components, **31** hard to both local mention heuristics, on a 512-article publisher-train census. The separate model-assisted evidence gate gives **0/24** jointly corroborated families and **0/12** hard families. Correct option counts are **50/96** for Llama and **33/96** for SmolLM2. All four choices are correct on **1/24** and **0/24** families before checking quotes. This construction stops before architecture fitting. [Source result](../../scripts/replay_inputs/maven_clause_binding/SOURCE_RESULT.md) · [Witness result](../../scripts/replay_inputs/maven_clause_binding/WITNESS_RESULT.md)

Across 12 new paired seeds, doubling SiLU’s even component improved generated colocated held learning-curve area **10.88 [8.52, 13.23] points**. Ordinary quadratic beat half amplitude by **5.60 [3.24, 7.95] points**. The paired split-factor effects with the same even-component increases were **−4.37** and **−0.85** points. [Matched amplitude test and uncertainty](../../scripts/replay_inputs/query_curvature_learning_dynamics/GAIN_RESULTS.md)

On **512 held HotpotQA article pairs** with controlled English notes and fixed learned evidence margins, the SiLU query gains **41.48 [32.81, 50.85]** points of complete-family learning area over affine. Removing its even component drops final accuracy from **100% to 0%**. A dot product with the instruction in its key reaches full accuracy at step **8** versus **128** for the SiLU query. [Five matched scoring heads, geometry, held controls and Lean](../../scripts/replay_inputs/english_route_composition/RESULT.md)

At the same generated fit NLL of **0.25**, the colocated SiLU gain is **+0.13 [−1.78, 2.47] points** and the quadratic gain is **−4.17 [−5.73, −2.69]**. At the earlier threshold of **0.50**, the SiLU gain is **+9.90 [5.82, 13.76]**. On the doubled-nuisance panel, stronger amplitude raises held NLL in all 16 measured matched-loss conditions. This exploratory reanalysis uses interpolated parameter states and pointwise intervals. [Exact fit-loss diagnostic](../../scripts/replay_inputs/query_curvature_learning_dynamics/MATCHED_FIT_LOSS.md)

On **14 diagnostic and 14 natural filler NOAA development contexts**, the untouched Llama reader chose A on all **448** presentations. Its diagnostic strict accuracy was **0/14** with target-only and full evidence, even though the exact typed endpoint matched all **112** views. The native competence gate stopped this carrier. [NOAA matched controls and readout audit](../../scripts/replay_inputs/noaa_precipitation_binding/READER_DEVELOPMENT_RESULTS.md)

In the same NOAA development panel, a two-pass mirror correction recovers **42/56** target-only queries and **28/56** full-evidence queries in both orders. Strict context accuracy is **4/14** and **0/14**. The label-free single-presentation correction fitted only on filler margins reaches **14/56** and **8/56**, respectively. [Option-bias diagnostic](../../scripts/replay_inputs/noaa_precipitation_binding/FORMAT_RESULTS.md)

In the frozen NOAA transport factorial, ordinary decimal numbers with A/B recover **112/112** target-only presentations and **61/112** full presentations. In the prespecified decimal Yes/No cell, the respective counts are **90/112** and **74/112**. All four output and number-format combinations recover **0/14** complete diagnostic contexts with full evidence. The native competence decision remains a stop, with the independent role unopened. [Transport results and scope counts](../../scripts/replay_inputs/noaa_precipitation_binding/TRANSPORT_RESULTS.md)

In 24 invented QuaRTz-style rule-by-scenario families, untouched Llama gets **43/96** full queries right in both orders and **0/24** strict families. The signed interaction is **+2.475 logits**, while both single-factor arms have exactly zero interaction and identical scores across hidden-factor reversals. The full competence gate misses. [Generated four-view canary](../../scripts/replay_inputs/quartz_interaction_canary/RESULTS.md)

On the same invented panel, the mixed term has the correct sign in **24/24** families in each order. Averaging aligned margins yields **8/24** complete families. The retrospective count is **2/24** after removing only the family offset and **24/24** after also removing both single-cue terms. These diagnostic projections use all four scores in each family. [Exact four-corner decomposition](../../scripts/replay_inputs/quartz_interaction_canary/MARGIN_DIAGNOSTIC_RESULTS.md)

On the archived generated learning runs, the four query heads reach **0.942–0.963** signed alignment with the local product direction across 12 paired starts. Doubling SiLU raises alignment by **0.0145 [0.0065, 0.0236]** and increases the zero-nuisance interaction from **7.68 to 11.74**. Under the larger nuisance scale both SiLU arms retain about **91.5%** of their own zero-nuisance interaction, compared with **100%** for the quadratic controls by construction. These are measurements of the fitted score function. [Checkpoint geometry and invariant probes](../../scripts/replay_inputs/query_curvature_learning_dynamics/GEOMETRY_RESULTS.md)

A matched loss comparison on 12 fresh generated starts gives **+1.69 [1.20, 2.18]** strict learning-curve area points for SiLU and **+1.29 [0.80, 1.78]** for quadratic under doubled nuisance. Both changes miss the prespecified +2-point floor, while ordinary-nuisance terminal accuracy is preserved. The colocated affine head remains at zero strict accuracy. [Joint margin results](../../scripts/replay_inputs/query_curvature_learning_dynamics/JOINT_MARGIN_RESULTS.md)

On a separate generated test with changing local cue orientations, SiLU on raw concatenated anchors solves **1,152/1,152** families in the familiar coordinate support and **0/1,152** in unseen orthogonal coordinates. Affine dot with explicit local anchor products solves **1,152/1,152** in both. The literal anchor census on the old fitting text gives **575/768** strict quartets for clause-first title assignment. [Six-seed coordinate transfer](LEARNING_DYNAMICS.md#ld05ld10-e074--use-local-anchors-to-test-transfer-across-cue-orientations) · [Training-only text census](LEARNING_DYNAMICS.md#ld05ld12-e075--check-literal-anchor-access-on-the-old-training-only-text)

In a generated anchor-certification benchmark, the angular rule certifies **97.53%** versus **69.53%** for the direct bound at the locked isotropic setting. From ready embeddings, fast algebra plus joint C++ dot/norm accumulation cuts the decision time **17.85–41.31%** relative to the same shared preparation with inverse trigonometry. Across that local CPU replay, all **745,472** factor decisions match. The original NumPy preparation misses the largest-batch speed threshold. [Generated abstention and matched hardware timing](LEARNING_DYNAMICS.md#ld05ld13-e078--remove-inverse-trigonometry-and-time-the-whole-ready-embedding-path)

### Explicit factor supervision in generated online adaptation

The matched teacher objective lowers late development normalized MSE by 0.3474 for K4 and 0.2380 for widened dot versus each scalar-only arm. The joint gate additionally required direct teacher-coordinate R² and improvement over the frozen prior in four of the same five seeds. One seed passed in both architectures. Neither held law panel was generated. [Five seeds, matched objectives and gate replay](../../scripts/replay_inputs/factor_supervision_development/README.md)

### QuaRTz with the supplied qualitative rule

On all **384** development questions, the paired original-order KAM–dot accuracy difference is **+4.17 [1.29, 7.12] points**, positive in all three checkpoint pairs. Untouched Llama scores **82.03%**, KAM **79.95%**, and dot **75.78%**. Averaging aligned margins across both option orders gives **83.59%**, **83.07%**, and **83.68%** respectively. Requiring both orders independently correct gives **75.26%**, **72.40%**, and **57.20%**. The supplied rule improves every original-order reader over its question-only condition. [Native score, answer-order controls, and replay](../../scripts/replay_inputs/quartz_matched_development/README.md) · [Publisher source audit](../../scripts/replay_inputs/quartz_verified_source/README.md)

### Controlled contextual evidence addresses

At width 48, true-address supervision increases measured eligible-attention mass to about 16.26%, with matched sham at 15.73%. The best strict-equality mean reaches 1.20% and no paired fit passes all development thresholds. Both held widths remain closed. [Matched objectives, true and sham counts, and replay](../../scripts/replay_inputs/contextual_address_supervision/README.md)

On 384 fresh generated first-alias contexts, supplying the true address for the native value head raises complete strict recovery from **0% to 99.00%**, with requested versus sham gain **[98.76, 99.23] points** across 20 frozen fits. The stock locator ranks the correct position strictly first on **16.32%** of rows. Same-position opposite-bit donors change the readout in the registered direction. [Address and value interventions](../../scripts/replay_inputs/contextual_alias_value_oracle/README.md)

## Retained file-clock temporal benchmark feasibility

The PyPI Simple Index census qualified two disjoint source cohorts. Commissioning retained **980 releases and 13 matched pairs across eight projects** from 2020–22. Independent replication retained **406 releases and 13 matched pairs across seven projects** from 2023–25. Both rereads reproduced all nine admitted cutoff prefixes and their complete capacity decisions. This is benchmark construction evidence based on retained unyanked artifact uploads. [Methods and four receipts](../../scripts/replay_inputs/pypi_retained_python_requirement/README.md)

## Exactness and external validity updates

On the frozen DREAM six-layout workload, physical staged scoring reduces paired median ready-window wall time by **40.14%** on RTX PRO 6000. The exact score-and-action gate misses. The new six-layout batches preserve pooled winners but drift in 333 archived triplets. The result gives a measured serving tradeoff with the full quality scope explicit. [Physical clock and fidelity table](../../scripts/replay_inputs/dream_staged_serving/README.md)

In an independently confirmed temporal PyPI cohort, typed time and calendar recency each recover **52/52** endpoints and **13/13** matched pairs. BM25 recovers **40/52** and **5/13**. The shared-budget project-equal typed–BM25 difference is **+23.21 [12.50, 33.93] points** across seven projects. The missing-clock advantage is a separate generated check. [Temporal comparison](../../scripts/replay_inputs/pypi_typed_temporal/README.md)

A same-batch DREAM control recovers **24,480/24,480** archived triplets for two RTX readers. Regrouping companion prompts reproduces all 96 mismatches in their earlier windowed baseline. The separate within-batch slot swap changes none. [Matched placement and full receipt](../../scripts/replay_inputs/dream_batch_fidelity/README.md)

The family-preserving DREAM repair passes the exact gate on all seven readers. It reproduces **85,680 full and 48,780 staged score triplets** and every archived action. Median ready-window savings are **40.14%**, with **40.29%** median p95-window saving, under the frozen reference batch plan. Three staged winners already differ from full scoring in the archived policy. [Complete seven-reader physical replay](../../scripts/replay_inputs/dream_mask_family_serving/README.md)

The fresh generated E394 alias alignment study solves **0/2,880** complete literal and key-following contexts and **0/1,440** complete two-form glossary contexts. Held strict row accuracy is **16.91%** with either aligned or mismatched keys, and aligned NLL is **1.87294 nats** against 1.79176 uniform. The exact symbolic reader solves every literal and individual glossary form. [Frozen features and matched baselines](../../scripts/replay_inputs/alias_metric_readability/README.md)

[December 2 matched results and research handoff](../../reports/learning_dynamics_dec02/HANDOFF.md)

The two follow-up DREAM scouts preserve **6,048 full** and **3,451 staged** score triplets and all **1,008** archived actions per pooled arm. Compatible cross-layout grouping reduces ready-window wall time **11.97–12.02%** for full scoring and **9.17–9.20%** for staged scoring. Staging remains **38.90–39.16%** faster within the two windows once both comparators use the stronger schedule. [Two matched physical loop replays](../../scripts/replay_inputs/dream_layout_pooling_scout/README.md)

## Generated retrieval geometry

With equal marginal exposures and 1,152 fit pairs per condition, rank-three strict cross-type recovery is **98.02%** when training covers all type pairings and **50.00%** when training covers the two diagonal pairings. The five-seed paired effect is **+48.02 [47.19, 48.75] points**. Complete-query recovery is 88.75% versus 9.48%. HPG CPU and RTX independently reproduce both decisions and the paired estimate. [Frozen generated benchmark and audits](../../scripts/replay_inputs/retrieval_pair_coverage/CPU_RESULT.md)

Exact sign certificates on a prespecified 60-pair covered sample find **20 forced and 40 reversible** under unrestricted bilinear fitting. The rank-three learner scores **40/40** and **76/80** across the corresponding paired gauge trials. [Fixed sample and exact certificates](../../scripts/replay_inputs/retrieval_sign_certificates/RESULT.md)

On fresh generated seeds, the scalar design reaches full rank at one cross comparison per query. Increasing exposure to six raises rank-three pair accuracy from **85.90% to 97.43%**, a paired **+11.53 [5.19, 15.89] points**. Complete-query recovery rises from **54.69% to 85.83%**. In a separate exact-margin diagnostic, the first full-rank dose already reproduces **5,760/5,760** held cross margins. That solver receives richer supervision than the fitted ranker. [Matched exposure sweep](../../scripts/replay_inputs/retrieval_pair_dose/RESULT.md) · [Exact margin diagnostic](../../scripts/replay_inputs/retrieval_exact_scores/README.md)

At a matched cross-pair budget where all candidate schedules have full scalar rank, a label-blind logdet chooser reaches **95.75%** strict held-pair accuracy versus **90.20%** for the four-draw uniform average. The five-seed paired effect is **+5.55 [2.35, 8.63] points**. Complete held queries recover at 78.44% versus 64.66%. [Schedule search and generated readout](../../scripts/replay_inputs/retrieval_pair_schedule/RESULT.md)

FinQA native source qualification preserves **883 official development questions**, **26,834 candidates** and **224 report components**. Broader report grouping and repeated questions exclude 2,768 original train questions, and one malformed entry quarantines a separate 13-row component. The freeze retains 3,021 fit and 449 internal tuning questions. [Source and role verification](../../scripts/replay_inputs/finqa_retrieval_source/README.md)

In the fresh shifted generated follow-up, directional scheduling lowers realized leverage **1.65%**. Strict pair accuracy rises **0.24 [−1.18, 1.84] points** over logdet, from 92.78% to 93.02%, while uniform reaches 93.74%. The fixed ranking gate misses. [Shifted workload and exact design audit](../../scripts/replay_inputs/retrieval_directional_schedule/RESULT.md)

With the same 32 measured comparisons and degree four, a four-edge separating cut preserves exact sign recovery under one silent error. A two-edge cut can leave every one of the 18 held signs undetermined. Random-start Adam gives **80.09% and 50.00%** respectively across 24 paired seeds, with a preregistered graph-by-noise contrast of **+1.50 [−10.42, +13.43] points** relative to clean training. On the robust graph, spectral initialization gives every held sign before training. [Matched noisy fits and verified reproduction](../../scripts/replay_inputs/noisy_rank_one_learning/README.md)

## FinQA native evidence ranking

On **883 official-development questions**, a supervised rank-16 residual learns on separate report components and reaches **69.74% complete support@3**, beside 58.10% frozen cosine, 57.76% BM25, 64.10% cosine plus table bias and 45.96% for the matched random-label fit. Against frozen cosine the five-seed gain is **+11.64 [8.25, 15.00] points**, with all five seeds improving. Author-question macro recall rises from 72.46% to 82.13% at three and from 80.91% to 89.13% at five. [Native metrics, runtime and HiPerGator jobs](../../scripts/replay_inputs/finqa_ranked_evidence/README.md)

On **123 same-page question pairs**, both strict exclusive rankings fall from 82.93% to 72.20%, while the conjunction with both complete support sets rises from 50.41% to 62.11%. The exact-width oracle/sham intervention qualifies zero pairs, leaving answer execution unmeasured. [Twin metrics and evidence availability](../../scripts/replay_inputs/finqa_ranked_evidence/README.md) · [Delivery qualification](../../scripts/replay_inputs/finqa_value_intervention/README.md)

The separately tuned cosine–BM25–type hybrid reaches **66.36% complete support@3**. The rank-16 gain is **+3.37 [0.27, 6.48] points**. The hybrid wins **85.37%** of both strict exclusive ranks beside the learned score's 72.20%, with a paired advantage of **13.17 [6.45, 20.00] points**. Swapping addresses within a twin drops endpoint-level complete support by 52.44 points under the hybrid and 42.44 under rank 16. [Matched hybrid and swap](../../scripts/replay_inputs/finqa_hybrid_and_crossover/README.md) · [Capture of ordinary and twin transition counts](../../scripts/replay_inputs/finqa_twin_diagnostics/RESULT.md)

The untouched FinQA test source contains **1,147 questions** and **35,862 candidates**. Of these, **109 questions and 19 structural twins** are independent of the earlier fit, tuning and assessed-development report components. The fixed freshly sourced evaluation floors miss. [Official test source qualification](../../scripts/replay_inputs/finqa_held_source/README.md)

The separate genuine-twin auxiliary loss preserves complete@3 (**+0.23 [−0.21, 0.68] points**) and raises strict paired ordering by **+0.81 [−0.50, 2.24] points** over its exact replayed baseline. The strict difference against its equally difficult, type-matched within-page negative control is **0.00 [−1.11, 1.11] points**. The registered compound gate misses. [Matched-native supervision and owner audit](../../scripts/replay_inputs/finqa_twin_supervision/README.md)

ContractNLI source qualification passes for **24 development and 64 held same-contract native entailment pairs**, with 20 and 46 distinct hypothesis pairings, respectively. The source stage freezes every original candidate and keeps assessment keys separate. [Source census and exact replay](../../scripts/replay_inputs/contractnli_fixed_inventory_scope/README.md)

The frozen FinQA official-test replay includes **1,147 questions and 167 twins**. Rank 16 gains **6.09 [2.95, 9.30] points** over the hybrid in complete@3 and loses **10.42 [5.19, 15.65] points** in strict reversal. The jointly strict and complete difference is **+0.60 [−5.80, 7.23]**. Shared report families make the full results descriptive. The separate 109-question report-disjoint slice is exploratory. A matched, fixed-address operand edit qualifies 230 cases across 148 conservative components before any reader evaluation. [Official-test results](../../scripts/replay_inputs/finqa_official_split_sensitivity/README.md) · [Operand-intervention capacity](../../scripts/replay_inputs/finqa_operand_capacity/README.md)

## ContractNLI evidence localization

On 64 held contracts with known hypotheses, the rank-16 residual beats the tuned hybrid in strict twin reversal (**68.75% vs. 45.31%**), complete@5 (**56.72% vs. 39.06%**) and strict plus both complete@5 (**30.00% vs. 14.06%**). Query macro AP is **57.23% vs. 48.68%**. The five-seed strict gain is **+23.44 [10.63, 36.56] points** and passes the registered test with both completion safeguards. This compares evidence on an Entailment subset with the fixed author inventory. [Matched arms, intervals and HiPerGator receipts](../../scripts/replay_inputs/contractnli_fixed_inventory_ranking/README.md)

The direct per-template control reaches **76.88%** strict reversal, **62.97%** complete@5, **39.06%** joint and **59.69%** macro AP. Against shared rank 16 the joint gain is **+9.06 [1.82, 17.27] points** and the strict gain **+8.13 [0.00, 16.77]**, with the strict interval touching zero under crossed template-pair and seed resampling. All 128 assessed hypotheses were seen in fit. [Direct comparator, original clocks and score contract](../../scripts/replay_inputs/contractnli_direct_template_control/README.md)

## Cached rank-16 score path

On RTX PRO 6000 the warmed paired ratio is **1.189×** for the held FinQA workload and **1.147×** for held ContractNLI, including host transfers and the full stable sort. All ranks agree. GPU score bits differ at 7,846 and 3,558 occurrences, respectively, and warmed peak allocation grows by 12.90 and 12.09 MB. The matched CPU comparisons preserve both score bits and ranks. [Timing, cold variance and memory](../../scripts/replay_inputs/retrieval_cached_factors/README.md)

## MultiRC source qualification

ERASER MultiRC retains **79 strict same-document question pairs** on the publisher test, one below the 80-component confirmatory threshold. The prespecified pooled publisher validation and test cohort contains **133 strict pairs** and is exploratory. A document-disjoint split of publisher train yields 2,466 fit questions and 779 tuning questions. These are only source metrics. [Exact inventory and rationale census](../../scripts/replay_inputs/eraser_multirc_fixed_inventory_source/README.md)

On the preregistered exploratory 133 free-form MultiRC twins, the CPU matched rank-16 head scores **29.77%** strict reversal versus **30.08%** for the tuned hybrid and **29.32%** for matched permuted labels. Complete@5 is **52.33%** versus **50.00%** hybrid and **52.93%** permuted. Strict plus both complete@5 is **20.15%** versus **21.05%** hybrid. All corresponding true-minus-hybrid paired intervals include zero. The 79-pair pure test remains separately reported. Independent HPG RTX features, fit and rank reproduce every reported metric and paired interval. [Paired CPU and RTX evidence results](../../scripts/replay_inputs/eraser_multirc_fixed_inventory_ranking/README.md)

## ContractNLI rank capacity and exact cache reuse

On the fixed known-template task, truncating the direct table to width 16 gives **76.25%** strict reversal, **63.28%** complete@5 and **39.69%** strict plus both complete@5. The registered −3 point retention bounds pass against the full direct table, and the portable full table reproduces every registered decision. These are fixed-checkpoint capacity diagnostics. [Matched truncation and polarity audits](../../scripts/replay_inputs/contractnli_direct_rank_truncation/README.md)

Caching on the original padded projection batches preserves every tested RTX score bit and rank. Warm end-to-end scoring and stable ranking improve by **1.291×** on FinQA and **1.231×** on ContractNLI. The additional logical cache footprint is **7.162 MB** and **1.751 MB**, with increased peak allocation and paired cold overhead. [Exact score cache clocks](../../scripts/replay_inputs/retrieval_occurrence_projection_cache/README.md)

## FinQA fixed-evidence reader intervention

The frozen RTX reader returns **0/690 grammar-valid programs** on 230 matched original/operand/sham triplets. The original condition reaches zero execution accuracy and 663 views hit the 96-token cap. The registered result measures the failure of the format-and-reader path on this panel. It supplies no inference on operand following. [Readout gate, clocks and source controls](../../scripts/replay_inputs/finqa_operand_reader/README.md)

## MultiRC convex relaxation and MASH-QA source capacity

The full shared MultiRC residual passes the optimization certificate and achieves **54.51% vs. 50.00%** complete@5 against the hybrid, **28.57% vs. 30.08%** strict reversal, and **21.80% vs. 21.05%** joint. The completion change is **+4.51 [0.38, 8.65] points**, while strict and joint intervals include zero. The original 79-pair source cutoff remains missed and the 133-pair role pool is exploratory. [Full matrix and matched controls](../../scripts/replay_inputs/multirc_convex_residual/README.md)

The MASH-QA literal-release source qualifies **411** same-document evidence twins. **126** fit both required support sets in a shared top-five shortlist. Archive validation and test counts differ from the publisher paper in reversed order. This result reports source capacity under the explicitly named file roles. [Source qualification with exact role provenance](../../scripts/replay_inputs/mashqa_literal_role_source/README.md)

## FinQA constrained readout

On the original 690 identical-input-identity views, the finite numeric grammar recovers **690/690** valid responses, including **639** explicit empty programs. Three matched triplets execute correctly and match their exact visible reference programs. The unchanged E434 source qualifies a correct menu program for all three views of **229/230** cases. The **+1.74 [0.42, 3.57] point** changed-versus-stale effect misses the fixed five-point gate. [RTX readout and exact reachability audit](../../scripts/replay_inputs/finqa_operand_constrained_reader/README.md)

### Forced-program check

On those same 230 triplets, removing only the empty-program branch raises correctly grounded triplets **3 → 30** and executable views **51 → 687 of 690**. Changed-versus-stale accuracy rises **1.74 → 14.78 points** with a forced-arm 95% interval **[10.36, 19.56]** and a passing sham safeguard. This policy was evaluated after seeing the earlier format outcomes. [Matched grade and HiPerGator clocks](../../scripts/replay_inputs/finqa_operand_forced_reader/README.md)

## MASH-QA held evidence localization

All **411** prespecified literal-test components enter the matched comparison. Rank 16 reaches **11.58% strict reversal** versus **7.06%** hybrid, **+4.53 [2.14, 7.01] points** with all five seeds favorable. Complete@5 improves **15.82% → 19.51%**, and strict plus both complete@5 moves **1.70% → 2.14%**. The strict gain misses the preset +5-point practical threshold. The strict comparison against permuted labels is **+1.31 [−1.17, 3.84] points**. [Full scorecard, separate 401-pair verification and RTX jobs](../../scripts/replay_inputs/mashqa_fixed_inventory_ranking/README.md)

With both queries available to a paired oracle, subtracting their score midpoint lifts learned strict reversal **11.58% → 54.06%** and hybrid **7.06% → 51.34%**. Learned complete@5 falls **19.51% → 17.27%**. Of 1,817 learned failures over five fits, **873** can clear all required comparisons under a shared bias and **944** have a wrong direction no such bias can fix. [Exact decomposition and matched intervals](../../scripts/replay_inputs/mashqa_paired_midpoint/README.md)

### Future independent role and external source screen

The source replay seals **772** unused original-train MASH-QA components in a new KAM held role. This is separate from the publisher’s original validation and test files. **674** have a strict pair with eligible position-matched background controls. The independent MMDocIR annotation screen gives provisional **297** layout-pair and **106** strong-pair components. No model outcome accompanies either source census. [MASH-QA disjoint role](../../scripts/replay_inputs/mashqa_pure_train_projection/RESULT.md) · [MMDocIR source and geometry limits](../../scripts/replay_inputs/mmdocir_annotation_capacity/README.md)

## Full-matrix retrieval objective throughput

On the generated 5,600-query FP64 ragged workload, grouping all equal-length-bucket rows into one GPU batch reduces the synchronized RTX objective-and-gradient call **46.83 → 5.41 ms**, **8.66×** on the paired median and faster in **12/12** rounds. Scoped allocation falls **2.046 → 1.105 GB**. The 32-row bucketed layout improves CPU time **203.68 → 142.79 ms** and is slightly slower on RTX. The grouped calculation preserves loss and stays within **6.72×10⁻¹⁶** relative gradient error for the full-width workload. [Fit callback and hardware receipts](../../scripts/replay_inputs/retrieval_ragged_fp64_throughput/README.md)

## One-query centering on fresh MASH-QA evidence

Over **772** unused source components, conditional centering improves strict reversal **9.43% → 14.40%**, **+4.974 [3.24, 6.79] points** over frozen rank 16, with all five fits favorable. The estimate falls one component-by-fit trial short of the exact +5-point criterion. Improvements are **+5.08 [3.50, 6.71]** against a global center and **+4.59 [3.03, 6.19]** against a donor center. Complete@5 rises **17.81% → 19.17%**, and joint@5 moves **2.05% → 2.59%**. [Full matched scores and preregistered decision](../../scripts/replay_inputs/mashqa_one_query_center/README.md)

On the same 772 components, equalizing shared positive mass during training moves strict reversal **9.43% → 9.22%**, **−0.21 [−0.67, +0.21] points**, and leaves the exact positive-direction rate at **52.07%** versus **52.05%**. Its completion safeguards pass. A separate two-field intervention gives **−0.194** points to the altered center and **−0.013** to the altered direction, with both intervals spanning zero. [Matched training null](../../scripts/replay_inputs/mashqa_shared_mass_training/README.md) · [Exact score-field interventions](../../scripts/replay_inputs/mashqa_center_direction_factorial/README.md)

The matched five-sentence reader test stops during source qualification. **49 of 772** assessment pairs and **43 of 361** eligible-to-screen tuning pairs pass all evidence matching rules, below the required **250** and **48**. No model or answer scores are reported. [Source qualification](../../scripts/replay_inputs/mashqa_reader_evidence_capacity/README.md)

An exact per-pair separator exists on all 772 fixed MASH-QA embeddings. A certified shared full-matrix directional fit gets **52.33%** paired direction versus **52.20%** for ordinary likelihood and **51.81%** with swapped labels. It gets **5.05%** raw strict versus **6.74%** ordinary. The directional gates miss. A numerical rank-16 objective lower bound exceeds the full iterate by **0.004242**, while both full and truncated fits recover **404** directional pairs with two cases changed. [Matched full-matrix comparison and exact local capacity](../../scripts/replay_inputs/mashqa_native_direction_capacity/README.md)

A separate joint capacity construction uses all assessment labels. A single rank-at-most-64 residual certifies **772 of 772** directions exactly. One rank-16 truncation certifies **601**. Holding the originally learned ranks and ties fixed instead, arbitrary per-pair increasing score maps could recover **80.70%** for ordinary scores and **76.94%** for inventory-conditioned scores. Both are diagnostic capacity bounds on the existing cohort. [Shared matrix witness](../../scripts/replay_inputs/mashqa_joint_direction_capacity/README.md) · [Exact rank-only feasibility](../../scripts/replay_inputs/mashqa_ordinal_attainability/README.md)

For strict raw single-query rankings, one full target-label-conditioned residual certifies **772/772** pairs, with **698** at rank at most 64 and **196** at rank at most 16 for the two fixed truncations. The full certificate also passes complete@5 on both endpoints for **136** of its strict pairs. The fit-only source census qualifies **1,340** components, including 1,105 beyond the historical fit roster. The separately trained assessment remains the comparison above. [Raw certificate](../../scripts/replay_inputs/mashqa_raw_joint_certificate/README.md) · [Fit-only eligibility](../../scripts/replay_inputs/mashqa_broader_fit_capacity/README.md)

The correction preserves every exact directional difference. It restores **266** of 1,645 theoretically repairable failures and loses **74** of 364 original strict successes. Another 1,851 original failures have a wrong direction beyond the reach of a shared score offset. [Exact transitions](../../scripts/replay_inputs/mashqa_one_query_center_transitions/RESULT.md)

QuAC's publisher validation annotations supply **712** source-disjoint pairs with opposed original answer addresses in fixed 12-token blocks. **685** have at least two exclusive blocks per side. Requiring all reviewer alternatives to agree on the block sets gives **130** pairs, **65** strong. LongDocURL supplies a conditional **300/212** page-evidence count under matched document identity. Its text-only subset gives **98/56**, below the 200/60 floors. Neither source census yields a model score. [QuAC census](../../scripts/replay_inputs/quac_span_capacity/README.md) · [LongDocURL census](../../scripts/replay_inputs/longdocurl_annotation_capacity/README.md)

The ConditionalQA publisher development census qualifies **49 strict / 45 strong** out of 59 fixed inventoried documents. It excludes 30 of 285 endpoints for ambiguous tagged evidence occurrences. This passes development source qualification only. [Exact author evidence coordinates and receipt](../../scripts/replay_inputs/conditionalqa_evidence_source/RESULT.md)

Across the fixed 772 MASH-QA pairs, a second target-label-conditioned full-matrix certificate preserves all strict reversals and raises joint complete@5 from **136** to **293**. Only **501** pairs are cardinality-eligible across both endpoints. The remaining **208** are unresolved by this construction. [Joint exact certificate](../../scripts/replay_inputs/mashqa_raw_complete_capacity/README.md)

On **128** reserved fit-history components, matching 235 historical anchors and 261 new components per arm, joint novelty selects a higher-effective-rank design yet raises mean projected query–key residual **0.741424 → 0.741575**. Query novelty moves its audit residual **0.004052 → 0.002957**. Both miss the 0.02 geometry gate. This computes a fit-design metric without learner or held scoring. [Exact original width stop and revised fit-only receipt](../../scripts/replay_inputs/mashqa_fit_width_geometry/README.md)

Using an independent 128-component fit-only reference to select the 261 additions lowers audit residual from **0.742225 to 0.733571**, a reduction of **0.008654** on the original reserved audit. Raw novelty reaches 0.741357 on the same reduced pool. The reference-targeted arm misses the registered 0.02 threshold. [Matched hash, novelty, target, and HiPerGator receipt](../../scripts/replay_inputs/mashqa_reference_target_geometry/RESULT.md)

On **64** generated lexical cue-switch pairs, untouched Llama 3 8B Instruct gets **0/64** exact unrestricted first tokens in each world. In the same sealed logits, the correct code ranks first among the 13 registered code tokens at all **128/128** endpoints and beats the alternate in both worlds on **64/64** pairs. A separately registered assistant prefill on another 64 pairs also gets **0/64** in each world. Both free-output gates remain failed. [Fixed gates, separate rank diagnostics, and HiPerGator receipts](../../scripts/replay_inputs/lexical_readout_calibration/README.md)

On those new assistant-prefill pairs, the correct code ranks first under the same 13-code criterion in **64/64** complete pairs and under the 28-token grouped case criterion in **64/64**. Every unrestricted winner is outside that larger roster, and the 13 canonical tokens receive a mean **0.6505% / 0.8348%** of full probability in the two worlds. The roster mass contributes **6.270590 / 6.532883** nats to the unrestricted loss. [Exact grade replay and aggregate decomposition](../../scripts/replay_inputs/lexical_prefill_membership/README.md)

On a new generated source with two records, both code words stay visible and swap their assignments. Untouched Llama ranks the correct code above the other in **64/64** complete pairs, passing the fixed 48-pair floor. The eight balanced cells each give 8/8. The fixed truth-orientation shuffle gives 32/64. Unrestricted first-token accuracy is 0 in each world. [Fixed-inventory source, decision and HiPerGator jobs](../../scripts/replay_inputs/two_record_lookup_competence/README.md)

The native key-and-value LAMBADA pilot reproduces historical baseline encodings bitwise on 64 calibration passages. At layers 0–7, authentic restoration improves word NLL by **1.364 nats** against its unedited host and authentic disruption worsens it by **1.189**. The shams damage predictions in both directions and all three layer bands fail the registered sham-relative gate. The separate 192-passage assessment remains closed. [Calibration table and HPG job receipts](../../scripts/replay_inputs/llama_kv_native_calibration/README.md)

## Whole-optimizer throughput and table-source scope

With CPU affinity and one host BLAS thread, the grouped RTX solver moves **197.22 → 30.06 ms** at 5,600 generated queries, **6.54×** paired, with identical four-call trajectories and independently checked terminal bounds. The earlier unbound full-solver timing misses its variability gate. [Both full optimizer runs](../../scripts/replay_inputs/retrieval_ragged_fp64_throughput/README.md)

The repaired HiTab annotation screen finds at most **28** eligible table IDs with exact computed opposing evidence and **16** strong pairs versus the **200/60** planning floors. The MASH-QA shared-positive experiment separately reaches **207** informative tuning components by fully expanding only the original train-derived tuning sources after the capped role found 50. [Repaired HiTab source](../../scripts/replay_inputs/hitab_repaired_annotation_capacity/README.md) · [MASH-QA tuning capacity](../../scripts/replay_inputs/mashqa_shared_mass_reweight_capacity/README.md)


## Retrieval geometry and causal readout

On the original 64 generated two-record families, switching only the queried drawer reverses the code ranking correctly in all **128/128** fixed-record comparisons. Every family passes both queries in both worlds. The unrestricted endpoint stays at zero. On a separate fresh 64-family cohort, under the admitted forced SDPA MATH BF16 path, the two-code gate again passes **64/64** with a mean paired margin of **21.1212 logits**. Eight technical families meet exact no-op and full-source-cut checks in both FP32 and BF16. [Matched query control, physical checks and job receipts](../../scripts/replay_inputs/two_record_mask_commissioning/README.md)

ConditionalQA supplies **401 strict / 374 strong** project-held original author-training document components and **49 / 45** distinct original development components. The held materializer retains all **802** endpoint requests and **81,558** original candidate occurrences. This is a source qualification and custody count. The author’s official test question member stays closed. [Source census and disjoint-role rules](../../scripts/replay_inputs/conditionalqa_project_held_source/RESULT.md)

On these **401** ConditionalQA pairs, the frozen MASH directional residual gives **53.37%** paired direction versus **53.62%** ordinary and **53.37%** swapped. Differences are **−0.25 [−1.50, +1.00] points** and **0.00 [−1.75, +1.75] points**. Both registered +5-point advantages are excluded by the matched intervals. Independent endpoint complete@5 is **8.85%** for directional and **10.10%** for the native development-selected hybrid. [All eight frozen arms and conventional endpoint metrics](../../scripts/replay_inputs/conditionalqa_transfer_geometry/RESULT.md)

Using the target labels, a separate shared residual and its fixed rank-at-most-64 truncation exactly certify **401/401** raw reversals, against **32/401** for the best frozen E495 arm. The full construction also completes both top-five lists on **33/401**, with **241/401** cardinality-eligible. Preserving the frozen direction and allowing any nonnegative coefficient gives at most **221/401** paired directions and **32/401** raw reversals. These are distinct finite representational capacity measurements. [Exact matrix and paired figure](../../scripts/replay_inputs/conditionalqa_transfer_geometry/RESULT.md) · [Exact scalar ceilings](../../scripts/replay_inputs/conditionalqa_exact_dose/RESULT.md)


On fixed MASH-QA fit history, the full-pool geometry gives a numerical ceiling **0.056553** above the archived hash baseline on the original audit. This leaves the **0.02** target unresolved under exact candidate quotas. The follow-on mathematical relaxation tightens the ceiling from **1** to **2/3** in a generated duplicate-direction example with an exact integer optimum of **1/2**. [Native fit-history bound](../../scripts/replay_inputs/mashqa_fractional_design/README.md) · [Fractional design proof](../../scripts/replay_inputs/fractional_ridge_ceiling_lean/README.md)

On the same fit-only audit, an outward fractional certificate encloses the exact optimum for the recorded projected features between **0.07628144** and **0.07637588** gain. Even the fractional lower bound exceeds the archived hash scalar by over 0.02. The integer design question remains open. The interval on reference is **[0.07981376, 0.07991508]**. [Rounding scope and HiPerGator receipt](../../scripts/replay_inputs/mashqa_fractional_outward/RESULT.md)


A separate ConditionalQA construction preserves all **401** raw reversals and all original 33 complete pairs while raising exact joint top-five delivery to **164/401**. Only **241** pairs have both support sets small enough to fit. Exactly **51** of the new witness’s complete pairs rely on the difference between complete top-five evidence and putting all supports ahead of every background row. The construction uses the target labels. [Exact follow-up and candidate constraints](../../scripts/replay_inputs/conditionalqa_support_capacity/RESULT.md)

In the seven-arm Llama masking assessment, the full cut equalizes all **128** full-vocabulary output pairs bitwise. Removing only direct source-to-readout edges leaves a paired sum of **19.980 [19.636, 20.316] logits**, versus **20.959** with no cut and the registered one-logit floor. The direct-cut arm preserves two-code correctness on **128/128** pairs. Unrestricted exact prediction is zero throughout. [All seven arms, matched shams and HiPerGator receipts](../../scripts/replay_inputs/two_record_mask_assessment/RESULT.md)

The original-mask Llama relay nomination checks 12 layer/row candidates on independent generated families. Stock reaches **64/64** with the two-code readout and **0/64** unrestricted. All 12 meet technical checks, but the largest mean donor effect is **0.137 logits** against the registered one-logit floor. There is no nominee and the fresh confirmation remains sealed. [All sites, paired effects and HPG receipt](../../scripts/replay_inputs/prequery_relay_nomination/README.md)

In the original 384-dimensional E5 score coordinates, satisfying all **13,140** required ConditionalQA comparisons needs residual norm above **2.951331** when ties are allowed. At raw margin 0.10 the strict lower bound is **23.210688**. The largest frozen residual is **1.264387**. An independently verified target-label upper remains **510.102916** across these floors. This diagnoses the fixed norm regime without a rank limit. [Unrestricted bounds](../../scripts/replay_inputs/conditionalqa_minimum_norm/RESULT.md) · [Rank-specific trials and frozen norms](../../scripts/replay_inputs/conditionalqa_norm_rank/RESULT.md)

An exact dual-coordinate check preserves **244,674** frozen native score values, **2,406** complete lists, and all tested score slopes and Fisher values across three ConditionalQA arms. A single coordinate stretch sends the directional query covariance effective rank from **179.10 to 1.00034**. The equality is a label-free representation diagnostic. [Bitwise checks and covariance spectra](../../scripts/replay_inputs/conditionalqa_score_gauge/RESULT.md)

The independent Evidence Inference Git validation roster gives an optimistic **289 strict / 8 strong** article candidates. The predeclared validation requirement is **40 / 12** before opening article text. The follow-up stops at the interval geometry. No model is fit or measured and the assessment role remains untouched. [Publisher provenance, scope and aggregate](../../scripts/replay_inputs/evidence_inference_validation_census/RESULT.md)

The full-constraint buffered solve certifies ConditionalQA residual-norm brackets **(2.955835825125, 3.057697414688]** at raw floor zero and **(23.634743823018, 23.874449950765]** at floor 0.10. Both satisfy the registered 5% bracket. Both upper witnesses directly clear all **13,140** original comparisons with exact dyadic weights. The target labels enter the construction. [Tight certificates and arithmetic check](../../scripts/replay_inputs/conditionalqa_buffered_norm/RESULT.md) · [Earlier working-set bounds](../../scripts/replay_inputs/conditionalqa_working_set_norm/RESULT.md)

The frozen ConditionalQA arms give **72, 59 and 71** rank-complete endpoints out of 802 for zero residual, ordinary and directional. At the archived scale, **26, 27 and 28** respectively remain guaranteed complete inside a forward-KL budget of **2⁻¹⁰ nats**. Both endpoints clear the same budget in **1, 3 and 1** pairs out of 401. Halving or doubling directional logits preserves the rank-complete count of 71 and moves its guaranteed count from 28 to 7 or 47. This is a probability sensitivity at fixed archived scores. [Complete per-budget table and paired estimates](../../scripts/replay_inputs/conditionalqa_topk_radius/RESULT.md)

On 128 fresh two-drawer Llama families, the block-16 earlier-row interchange shifts the two-code margin toward the donor by **10.831 [10.539, 11.124] logits** under the original mask and **16.143 [15.801, 16.485]** after the direct-cue cut. The two matched shams remain below 1.08 logits. The increase from the cut is **5.312** with a corrected lower bound of **5.146**. The post-query group alone yields **10.206** and **15.136** logits. Stock passes both queries in both worlds on 128/128 families under each mask and produces the exact first token unrestricted on none. [All 20 arms, controls, and HiPerGator receipts](../../scripts/replay_inputs/grouped_llama_relay/RESULT.md)

The five frozen E495 residuals have different observable doses on the original MASH fitting rows. Ordinary product RMS is **0.030643**, directional **0.002319**. Matching the four nonzero arms at directional RMS yields ConditionalQA paired direction counts **214 directional, 215 ordinary, 215 swapped**, with both complete at five in six twins for each of these three arms. Matching at ordinary product RMS gives **203, 215 and 184** paired directions. Results remain diagnostic on the reused panel. [Reference score energy](../../scripts/replay_inputs/score_reference_energy/RESULT.md) · [All locked operating points](../../scripts/replay_inputs/conditionalqa_matched_reference/RESULT.md)

At a ConditionalQA Frobenius cap of **1.265** the sign-only partial-capacity error interval improves to **[5, 272]** of 401. The raw 0.10 margin error interval is **[80, 400]**. A target-label shared residual in the same norm ball obtains **129** strict pairs, compared with the best frozen count of 32. The partial-capacity optimum remains open. [Group error bounds](../../scripts/replay_inputs/conditionalqa_partial_capacity/RESULT.md) · [Exact new feasible counts](../../scripts/replay_inputs/conditionalqa_disjoint_capacity/RESULT.md)

FEVEROUS source qualification finds **1,209 strict / 493 strong** development page groups after excluding any known alternative evidence of the competing claim. The strong count includes **464** with no recorded singleton alternative and **40** with entirely prose alternatives. This opens later candidate-bank qualification under the 40/12 gate. It does not use page contents, training, publisher blind test, or model scores. [Origin checks and source-count scope](../../scripts/replay_inputs/feverous_evidence_census/RESULT.md)


On a fresh 128-family Llama locker template, the block-16 six-row visible-menu band shifts the two-code margin **5.398 [5.240, 5.558] logits** under the original mask. The full 18-row shift is **5.713 [5.559, 5.868]**, and the other 12 rows together shift **0.138 [0.117, 0.158]**. Only the menu band passes the prespecified isolated and complement tests. The direct-cut full-group shift rises by **6.282** logits, with adjusted lower bound **6.051**. Stock is 128/128 in two-code selection and 0/128 unrestricted across all four cells of a family. [All interventions and score receipts](../../scripts/replay_inputs/localized_llama_relay/RESULT.md)

Five matched retriever objectives pass a common product score RMS cap of **0.016480919** on 235 MASH-QA fit components. Full-support, ordinary, directional, exclusive query-wise and role-permuted objectives get **116, 110, 6, 5 and 1** pairs with both full support sets at five on those same fitting data. The respective raw strict counts are **235, 204, 226, 235 and 13**. All independently verified objective gaps are below **0.0001**. Fresh transfer remains unmeasured. [Fit-only counts, numerical gates and protocol](../../scripts/replay_inputs/retrieval_fit_admission/RESULT.md)

Combining overlapping signed certificates and verifying one new whole-panel residual tightens the ConditionalQA strict error brackets at norm 1.265 to **[5, 251]** at floor zero and **[85, 400]** at floor 0.10. The floor-0.10 bracket at norm 2 tightens to **[56, 399]**. Other cases are unchanged. These are target-label capacity certificates on the original 401 pairs. [Complete bounds and rational certificates](../../scripts/replay_inputs/conditionalqa_overlap_capacity/RESULT.md)

On author FEVEROUS development, exact same-table annotations give **106 strict / 66 strong** page components. Checking the full TabVer carrier, positive sets, and unique nonempty bare cell values retains **53 / 33**. A same-cell-type sensitivity gives **50 / 30**. Physical banks range from 12 to 249 cells. This passes the 24 / 8 development source gate. It supplies no model scores. [Data provenance and exact source eligibility](../../scripts/replay_inputs/feverous_full_table_census/RESULT.md)

The frozen FEVEROUS original-train allocation stops. **310 strict / 151 strong** components survive full-table checks, original-development reservation and recorded history exclusions, against the **376 / 116** requirement. The pre-exclusion full-bank strict count is 342. This is a source-capacity failure. No new roles or scores were produced. [All attrition counts and source commitments](../../scripts/replay_inputs/feverous_full_table_census/RESULT.md#the-original-train-allocation-stops-at-source-capacity)

### Relocated menu, fit identifiability and visible table headings

On **128** fresh generated Llama families, swapping the menu and an equal-width neutral fragment moves a seven-row block-16 donor effect with the menu. The menu-minus-neutral shifts are **7.310** logits when the menu is early and **8.816** when it is late. The averaged effect is **8.063 [7.852, 8.275]** with a corrected lower bound of **7.774**. Both menu writes beat both matched shams at their respective positions. The mean row displacement is about 2.4 in menu bands and 0.53 in neutral bands. The first equal-dose follow-up stopped before inference when seven of 20 commissioning code words failed the locked token-width check. [Dose protocol and source qualification](../../scripts/replay_inputs/menu_equal_dose_source/RESULT.md) [Physical replay, controls and exact scope](../../scripts/replay_inputs/menu_position_crossover/RESULT.md)

On the old **235-bank MASH-QA fit geometry**, full rank of both E5 marginal charts makes the product grid sensitive to every nonzero residual. Counting the within-bank contrasts certifies a fixed **at least 60-dimensional family of rank-at-most-six** residuals that preserve the original fit-bank score differences exactly. There are 2,304 coefficient dimensions and at most 2,244 remaining equations after omitting the 378 widest endpoints via a common left factor. This is an existence bound in exact arithmetic. [Exact fit census](../../scripts/replay_inputs/fit_joint_nullity/RESULT.md) · [Lean proof](../../scripts/replay_inputs/fit_joint_null_lean/README.md)

E640 constructs a rank-at-most-six residual on the same fixed fit features. The exact product of stored binary64 factors has product RMS **0.01648088725**, centered same-bank RMS **at most 8.862 × 10⁻¹²** and maximum same-bank spread **at most 1.347 × 10⁻¹¹**. All **470** full lists and **742,812** strict comparisons retain their order. One certified off-bank contrast shifts by at least four times the registered product RMS dose. [Numerical certificate and replay](../../scripts/replay_inputs/fit_joint_null_constructive/RESULT.md)

Visible row and column headings raise the native FEVEROUS author-development capacity from **53 strict / 33 strong** to **76 / 43**. Under original-train development reservation and the recorded history exclusions, qualification gives **439 / 223** with headings versus **310 / 151** with bare values, and allocates **128 fit, 48 tuning and 263 project-held** components. The held panel comes from original author train. [Source constraints and capacity](../../scripts/replay_inputs/contextual_feverous_source/RESULT.md)

Across those **263** held claim pairs, **frozen E5** gives strict reciprocal ordering on **13 bare, 14 reassigned, and 14 correctly headed** pairs. Correct headings gain **+0.38 [−1.90, +3.04] pp** over bare and **0.00 [−1.14, +1.14] pp** over reassignment, missing the respective **+5** and **+3 pp** strict thresholds. Both complete-at-five safeguards pass. Both complete at 25 rises from **122 bare / 133 reassigned** to **137 correctly headed**, a descriptive gain of **+5.70 [+1.52, +9.89] pp** over bare and **+1.52 [+0.38, +3.04] pp** over reassignment. BM25 gets **17 / 20 / 22** strict and **137 / 137 / 140** complete at 25 in the same arm order. The matched reassignment preserves the exact contextual score multiset per query. [Full results, intervals and token-atom ceilings](../../scripts/replay_inputs/contextual_feverous_retrieval/RESULT.md)

On official WikiSQL development, exact agreement of the author SELECT and WHERE annotations with the original SQLite cells qualifies **4,779** projected-answer endpoints across **8,421** questions. The source yields **458 strict / 2 strong** independent components against the **24 / 8** gate. The strong gate misses and model evaluation stays closed. [Source rules and count receipt](../../scripts/replay_inputs/wikisql_structured_source/RESULT.md)

The held SemEval directional source qualifies at most **four Cause–Effect** and **one Component–Whole** opposite-direction pairs against **12 per relation**. Under the conservative transitive source rule, **2,599/2,717** official test rows connect to training through normalized spans or text. This closes the matched crossed-role study at source qualification. [Exact capacity, source scope and replay](../../scripts/replay_inputs/semeval_crossed_role_capacity/RESULT.md)

The authored ROPES contrast release yields **one calibration and two held** fixed-question situation components against **24 and 72**. Only **21** independent components survive the historical reservations across all edit types. The registered transfer comparison closes at source qualification. [Authored contrast capacity and scope](../../scripts/replay_inputs/ropes_authored_context_contrast/RESULT.md)


### Ordered field assignment on held Cartesian banks

The two matched convex fits see the same complete banks with the same 1,089 trainable coefficients. Their score maps respectively assign alias matches by field or average both assignments. A family passes strict top one only when both queries win across both layouts.

| Generated held role | Families | Ordered strict top one | Symmetric strict top one | Ordered strict reciprocal |
| --- | ---: | ---: | ---: | ---: |
| Familiar aliases, unseen 2×2 pair | 1,280 | 1,280 | 0 | 1,280 |
| Familiar aliases, unseen 4×4 inventory | 256 | 256 | 0 | 256 |
| One entirely unexposed alias | 256 | 0 | 0 | 256 |

Changing just two unobserved coefficients per panel keeps **16,384/16,384** fitting logits bitwise identical and reverses **32/32** designated held views. The ordered fit reached maximum independent gradient norm **7.28 × 10⁻¹³**. These are exact generated-bank comparisons over the two declared score maps. [Numerical fit and control replay](../../scripts/replay_inputs/field_assignment_learning/RESULT.md) · [Verified loss factorization and ranking](../../scripts/replay_inputs/field_assignment_geometry_lean/README.md)


### Match the Llama donor write norms

At the same absolute coordinate, all **14,336** fresh paired groups meet the common BF16 dose, direction and eligibility requirements. The active menu advantage is **0.233 [0.217, 0.249]** logits with adjusted lower bound **0.212**. Both matched shams are below **0.016**. The registered test excludes a one-logit effect at this dose. [All four matched cells and HiPerGator receipts](../../scripts/replay_inputs/menu_equal_dose_assessment/RESULT.md)

The MASH-QA observation replay certifies that selecting 60 score differences from a single matched bank permutation identifies the stored near-null chart. The selected map has minimum gain at least **1.741 × 10⁻⁹**. The original map has certified upper bound **5.125 × 10⁻¹⁴**. An equally sized canonical subset yields no positive certificate. These are fit-feature geometry measurements with no labels or trained heads. [Cross-bank intervention](../../scripts/replay_inputs/fit_joint_observation/RESULT.md)

### SQUALL development source capacity

The pinned author development roster gives **2,246** original question and SQL joins across **336** tables. The structural gate retains **6** candidate components including **2** nonliteral column cases against the required **48/12**. This stops before semantic review and model evaluation. [Source census and exclusion audit](../../scripts/replay_inputs/squall_field_source/RESULT.md)


### Cross the donor direction and recipient state

On **128** fresh Llama families, the menu-source advantage at a shared low dose is **0.281 logits** in a menu recipient and **−0.005** in a neutral recipient. The balanced direction effect is **0.138 [0.128, 0.148]** and recipient-state effect **0.149 [0.139, 0.159]**. The adjusted upper limit for the pooled direction is **0.1515**, below the registered one-logit magnitude. Of **14,336** row groups, **14,328** satisfy all positive matching checks and the remainder stay in the denominator with simultaneous no-ops. [All factorial effects and controls](../../scripts/replay_inputs/crossed_recipient_assessment/RESULT.md)

### Resolve the selected score differences in observable units

On the same MASH-QA fit features, the exact product-reference noise amplification of the E651 selected chart lies between **0.126** and **0.6623**. A direct fixed grid with **12 fractional bits** per selected residual contrast gives error at most **0.00062623** in product-reference RMS, or **3.80%** of the registered score dose. This is a fixed-chart recovery certificate for scalar residual observations. [Geometry and all resolutions](../../scripts/replay_inputs/product_chart_resolution/RESULT.md)

### Correct header attachment on IM-TQA development

On **177** original Mandarin development questions, frozen multilingual E5 beats both same-row and same-column rivals on **17 bare / 151 correct / 7 reassigned** cases. BM25 gives **1 / 141 / 1**. Complete@5 on each full bank is **4 / 169 / 42** for E5 and **13 / 167 / 26** for BM25. The equal-table E5 estimate is **+80.63 [65.78, 89.86] pp** for correct versus reassigned, resampling 27 project-defined dependence components. The three banks preserve physical gold cells and candidate counts. Publisher-annotated headings are supplied by the renderer, and this is a development comparison. [Exact checks, all lanes, and controls](../../scripts/replay_inputs/imtqa_header_attachment/RESULT.md)

### Matched native rival supervision on IM-TQA test

On **152** original Mandarin test questions, the registered same-row versus same-column training interaction is **−1.01 [−4.92, +1.81] pp** at the equal-table estimand, below the +10-point gate. Frozen E5 / row-rival / column-rival / mixed reach **91 / 90 / 87 / 86** stable top one and **96 / 97 / 93 / 92** strict both lanes. The three frozen-feature fits share centered training score RMS and achieve certified objective gaps below **1.24 × 10⁻¹³**. All 6,706 complete-bank candidate occurrences are retained. [Full ranking outcomes, intervals and independent replay](../../scripts/replay_inputs/imtqa_matched_observation_learning/RESULT.md)

The independent fit-only replay finds **9.509°** between the row and column initial descents. Each matched fit stays within **1.438°** of its own initial descent. The exact assignment changes **124/124** per-gadget derivatives. This audit explains the scale of the training intervention in the registered score chart and does not rescore the test role. [Geometric fit diagnosis](../../scripts/replay_inputs/imtqa_fit_directions/RESULT.md)

Independent exact-role source checks stopped before scoring. German TableQA qualifies **0/61** eligible government fit tables under the original rectangular full-bank rule. TAT-QA development has **0/24** required both-axis components and **0/8** required diagonal components under the exact direct-lookup rules. [German source qualification](../../scripts/replay_inputs/german_table_cell_source/RESULT.md) · [TAT-QA source qualification](../../scripts/replay_inputs/tatqa_cell_source/RESULT.md)

### Exact fitting geometry on generated matched rival banks

With the same curvature eigenvalues, rotating the principal directions reverses the raw-gradient fit sign from tight to wide in **24/24** generated settings. No sign reverses under the aligned control. In the wide rotated case, inverse-curvature selection gets **164/192** strict reciprocal successes on aligned held bank evaluations against **4/192** for raw-gradient selection. On transverse banks, the same comparison gives **0/192** against **192/192**. Each lane has 96 distinct banks crossed with two common-descent settings. These are complete banks and a convex quadratic fit in a fixed two-dimensional score chart. [Exact schedule enumeration and all held roles](../../scripts/replay_inputs/rival_curvature_transfer/RESULT.md)

### Joint ranking on two generated roles

In the rotated wide regime, the best pure balanced schedule makes both fit-role contrasts positive in **6/12** panels. The exact fractional schedule makes both positive in **12/12** and gives **75/192** strict reciprocal successes across paired aligned banks, against **44/192** for the pure schedule. Each comparison evaluates 96 distinct generated families at two common-descent settings. With a mild held-axis tilt the corresponding values are **72/192** and **43/192**. With the second role reversed, first-axis inverse-curvature selection beats the fractional design **171/192** to **15/192**. [All fits, held banks and sharp certificate](../../scripts/replay_inputs/two_role_schedule/RESULT.md)

### Nonlinear effect of a fixed Llama donor displacement

On **128** generated families, a complete menu write changes the two-code margin by **8.877 [8.573, 9.178] logits**. The raw half-dose and exact weighted midpoint lie **1.10476** and **1.10477** logits below the affine chord, with adjusted one-sided lower bounds **0.98837** and **0.98856**. All registered cross-layout geometry and stock gates pass. The result concerns the represented finite response under this mask and readout. [Full dose curve, exact outputs and HPG receipts](../../scripts/replay_inputs/menu_weighted_midpoint_assessment/RESULT.md)

A fresh crossed intervention on **128** families gives a midpoint deficit of **1.430 [1.348, 1.510] logits**. Centering the two displayed-code rows contributes **1.384 [1.307, 1.459]**. The endpoint interaction between those two rows as a group and the other five menu rows contributes **0.048 [0.043, 0.054]**. The registered marginal-dominance and positive-interaction gates pass, including the three FP32 equivalence checks. This is a controlled change in the two-code margin of a frozen Llama suffix. [All terms, matched controls and HPG receipts](../../scripts/replay_inputs/crossed_menu_chord/RESULT.md)

A fresh 96-family three-group intervention separates the two displayed-code rows. Their individual bends sum to **0.785 [0.737, 0.833] logits**, and their within-group interaction adds **0.443 [0.422, 0.464]**. This admits marginal bending dominance and a practical positive interaction at the same frozen Llama cut. [Nested result and 30 registered tests](../../scripts/replay_inputs/nested_code_rows/RESULT.md)

The separate six-cut study completed **64** commissioning families and **768** exact stencil groups. It stopped before scoring held families under its fixed workload rule. [Terminal decision and scope](../../scripts/replay_inputs/llama_six_cut_commissioning/RESULT.md)

### Trained KAM head probability and write intervention

Across three fixed trained radial and dot pairs on 128 independent mirrored bitemporal families, the tested radial head's query-refit KL is **0.00000277**, **0.0001084**, and **0.0000278** nats by seed. The whole-roster native minus refit full payload margin is **−0.0000155 logits**. No radial view satisfies the combined geometry gate. Stock joint strict counts are **128, 88, 107 / 128** versus **123, 126, 125 / 128** for the separately trained dot checkpoints, and one radial seed misses the stock floor of 103. The planned common-family causal decision stays on hold. [Native, same-key, energy-drop, sham and affine controls](../../scripts/replay_inputs/trained_radial_write/RESULT.md)

### Trained KAM all-head geometry

A read-only audit completes **6,144/6,144** held head-by-input views across the same three trained KAM checkpoints. At the final block, **0/3,072** meet the KL reference and **0/3,072** meet the analytical write reference. At the first block, **1,022/3,072** meet both numeric references. The two groups have the same source panels and probability-fit rule. The fresh causal comparison fixed first-block heads using only the original 32 commissioning families. [Weighted energy, absorption and write diagnostics](../../scripts/replay_inputs/radial_head_geometry/RESULT.md)

### Fresh early-head test of the native radial write

Across **128** new mirrored generated families, the three fixed first-block sites admit **96**, **87** and **58** two-world families under the actual geometry and matched-sham checks. The native write's full-payload margin improves **0.00318 [0.00048, 0.00715] logits** over the same-key dot refit and **0.00179 [−0.00135, 0.00592] logits** over the dose-matched sham. Both intervals exclude the registered **+0.10-logit** practical effect. Native, refit and sham retain the same strict paired accuracy counts. [All-arm measurements and HiPerGator receipts](../../scripts/replay_inputs/early_radial_write/RESULT.md)

### Direct fixed-key recovery of the native value write

A label-free GPU audit finds effective dot queries that reconstruct the trained radial write in **460/768** views, including **315/552** with measurable KL and write differences. The same-key forward-KL refit matches **0/768** under the same full-coordinate tolerance. All matches reproduce independently in FP64. The other numerical attempts leave feasibility unresolved. [Operands, exact tolerances and per-site aggregate](../../scripts/replay_inputs/fixed_key_value_refit/RESULT.md)

### Fixed-key write recovery under finite score budgets

On the same **768** archived trained-head views, a finite score-oscillation certificate excludes **167** at **0.125 nats** and **4** at **0.25 nats**. Direct dot queries give **63**, **188** and **343** constructive matches at **1**, **2** and **4 nats**, respectively. Each remaining view at a given budget is unresolved. The budget is the range of centered logit changes around the same-key KL anchor. [Derivation, scope and pooled receipt](../../scripts/replay_inputs/fixed_key_logit_budget/RESULT.md)

### Dose-matched assessment of early KAM suffix sensitivity

On **128** new mirrored families with three frozen sites, the native radial odd margin is **0.00138 [−0.00023, 0.00303] logits**. An explicitly label-assisted gradient direction in the same head's output span gives **0.05082 [0.04802, 0.05375]**, a gap of **0.04944 [0.04652, 0.05251]** at the same realized dose. Both test contrasts exclude the registered +0.10 headroom threshold. [Finite signed controls and HiPerGator receipts](../../scripts/replay_inputs/suffix_write_response/RESULT.md)

### Original-FP32 recovery on fresh mirrored families

The original decoder's selected write and all 192 task logits agree with native within tolerance on **452/768** held views and **177/384** both-world model–family pairs after direct same-key fitting. The KL refit recovers zero at the same thresholds. The paired family improvement is **46.09 [41.41, 50.78] points**. The maximum admitted logit discrepancy is **0.00000620**. [Scope, counts and HiPerGator receipts](../../scripts/replay_inputs/represented_direct_write/RESULT.md)

### Expanded write-dose sensitivity on fresh mirrored families

At **4×** native write norm the head-span projected gradient gives **0.21462 [0.19709, 0.23689] logits** of matched signed odd response, versus **0.01892 [0.00956, 0.03126]** for the radial direction. The gradient response crosses the practical +0.10 floor and scales proportionally between 1× and 4× within the registered margin. The radial 4× interval stays inside ±0.10. [Four-dose receipts and all adjusted decisions](../../scripts/replay_inputs/suffix_dose_response/RESULT.md)

### Coherent-text score-to-write crossover

At the frozen first contextual head in six TinyStories decoders, the controlled anisotropic score clears the KL floor on **667/768** model–story views. **640/768** clear both KL and write floors, and **222/768** clear all three including the terminal-logit floor. The two affine-value controls produce exact terminal equality. [Held role, thresholds, and pooled byte-likelihood measurements](../../scripts/replay_inputs/coherent_text_write_geometry/RESULT.md)


### Held next-byte learning and frozen score transfer

The six matched byte-model endpoints use train-only selections on 256 TinyStories stories. On 128 fresh TinyStories stories, nonlinear versus affine improves NLL by **−0.000092 [−0.001954, +0.001896]** nats per byte and versus stock by **+0.000155 [−0.000789, +0.001117]**. On 128 project-held WikiText-103 training-shard articles the frozen contrasts are **−0.003549 [−0.014162, +0.005539]** and **−0.005576 [−0.015215, +0.001923]**. All physical cells complete, and neither role meets the appropriate joint practical gate. Scores are for one next-byte target per held source group. [TinyStories accuracy and physical receipts](../../scripts/replay_inputs/learned_text_score_direction/RESULT.md) · [WikiText accuracy, stock controls and receipts](../../scripts/replay_inputs/frozen_wikitext_score_transfer/RESULT.md)


### Same-key matched affine write tangent

The unrestricted retained score chart reproduces the nonlinear write tangent numerically across **384** prior TinyStories validation views. The matched unit RMS budget excludes a 10% tangent match on **143**, while **106** have a verified 5% match. Physically issuing the fitted affine direction reproduces both the post-OV write and centered terminal logits within the 10% relative tolerance on **83/384** at +1/16, and **3/384** at the adaptation coefficient. The original affine direction gives zero at those doses. [Paired dose results and exact numerical certificates](../../scripts/replay_inputs/affine_write_shadow/RESULT.md)


### Controlled effect of changing memory membership

On 128 project-held WikiText articles in the three routed checkpoints, keeping the stock support set decreases the nonlinear edit's NLL by **0.002814 [0.000423, 0.005613]** nats per byte. The residual-minus-affine membership effect is **+0.000308 [−0.004027, +0.004782]** and the joint mechanism floor is unmet. The three no-memory controls have exact live/locked predictions. [TinyStories reference, complete membership counts and ordinary-native fidelity](../../scripts/replay_inputs/native_membership_likelihood/RESULT.md)


### Direct finite write fit and a larger affine score budget

On the already frozen TinyStories validation and project-held WikiText roles, a finite affine fit at the original score budget recovers both the post-OV write and terminal logits within tolerance on **10/384** and **26/768** views. The original tangent control gives **3/384** and **2/768**. A fourfold budget yields **273/384** and **504/768** same-key matches. [Exact issue, budgets, full errors and comparative intervals](../../scripts/replay_inputs/finite_affine_write_shadow/RESULT.md)


### Independent WikiText affine-write replication

On **128 new article components**, the fourfold finite affine score budget achieves joint write-and-logit reproduction in **513/768** views, **66.80% [63.28%, 70.31%]**. The onefold finite fit gives **25/768** and tangent fit **3/768**. Fourfold improves **63.54 [60.16, 66.93] points** over onefold. Both registered lower gates pass. The role is label-free and held from the original WikiText article groups. [Source audit and native replication](../../scripts/replay_inputs/fresh_wikitext_write_geometry/RESULT.md)

### Which score directions move the native decoder?

On the same 128 articles and six frozen checkpoints, the original key-energy residual supplies **36.88% [36.15%, 37.60%]** of the best stock-weighted non-affine write tangent. At native score RMS **1/16**, the strongest non-affine direction gives **3.07× [2.70, 3.49]** its centered-logit slope. The top affine direction gives the largest mean near-stock motion. [Matched score geometry and exact controls](../../scripts/replay_inputs/native_score_operator_geometry/RESULT.md)

At the fitted dose, with downstream memory membership fixed to stock, the original energy direction gives mean odd terminal motion **0.313 [0.021, 0.759]** above the principal non-affine score direction. Its largest five views account for **42.1%** of the motion. The live-minus-locked interaction is **−0.043 [−0.091, 0.0002]**. [Fitted-dose crossover](../../scripts/replay_inputs/score_operator_route_mechanism/RESULT.md)

The independent-source TinyStories validation check reproduces the near-stock ordering. Key-energy supplies **36.80% [35.69%, 37.92%]** of the best non-affine tangent, and the principal non-affine edit gives **2.80× [2.44, 3.28]** the energy direction's terminal slope at RMS 1/16. [Cross-source role and registered gates](../../scripts/replay_inputs/tiny_score_operator_replication/RESULT.md)

### Finite rare-key mechanism

With stock memory membership fixed on the WikiText geometry role, clipping at matched RMS decreases mean odd terminal motion from **0.7925** to **0.1565**. Pinning the small-probability keys' total mass while preserving both edited conditional rows decreases it to **0.1670**, a **78.93% [66.63%, 86.76%]** reduction. These are label-free causal motion measurements on reused inputs. [Clipping](../../scripts/replay_inputs/rare_key_clipping/RESULT.md) · [Group-mass intervention](../../scripts/replay_inputs/rare_group_mass_mechanism/RESULT.md)

Holding an equal amount of stock mass selected from the high-probability end leaves mean odd motion at **0.79162**. The paired high-minus-rare mass-hold difference is **0.625 [0.328, 1.095]**. [Matched-mass control](../../scripts/replay_inputs/equal_stock_mass_control/RESULT.md)

The rare-mass hold reduces mean terminal forward KL from **0.00399755** to **0.00000894** nats, **99.78% [96.80%, 99.93%]**. The five largest views account for **95.5%** of the original mean. The metric captures predictive redistribution relative to stock on this label-free role. [Predictive motion](../../scripts/replay_inputs/rare_group_predictive_motion/RESULT.md)

### Independent backbone commissioning on generated inputs

Untouched Llama-3-8B-Instruct replays the prepared-key radial score and its dot-plus-key-energy expansion with identical terminal logits on two generated 256-token inputs. At layer 16, matched signed score edits at RMS 1/16 give mean terminal Fisher slopes of **0.1982** for the affine mode, **0.1446** for the non-affine mode, and **0.1428** for the key-energy residual. The two-view commissioning assay has no task labels. The apparent affine and non-affine ordering changes between probe and physical issue doses. [Exact checks and HPG receipts](../../scripts/replay_inputs/llama_score_geometry_commission/RESULT.md)

On 48 held MuSiQue questions with labels excluded from the worker, the tied score formulations again give identical terminal logits. The paired terminal Fisher contrasts are **−0.0205 [−0.1220, +0.0882]** for non-affine versus affine and **+0.0162 [−0.0857, +0.1222]** for non-affine versus key energy. The finite score cap binds in all 48 views at both requested levels, yielding one effective dose with mean RMS **0.03689**. [Held Fisher replay](../../scripts/replay_inputs/llama_score_geometry_commission/held_fisher/RESULT.md)

The complementary 48-question MuSiQue role realizes RMS **0.01722** and **0.03444** with distinct BF16 writes and logits for every same-sign cross-dose comparison. The mean normalized slope falls in all three arms, while the pointwise paired intervals for raw odd movement changes and both direction-by-dose interactions include zero. [Complementary Fisher check](../../scripts/replay_inputs/llama_score_geometry_commission/relative_fisher/RESULT.md)

On 12 generated Llama attention banks with rounded keys, values and head-output projection, the direct outward replay certifies positive write gaps on **12/12** at a query radius of 1% of the stock norm. The minimum positive lower bound is **0.04934** in post-projection Euclidean distance. At 10% the direct certificate is unresolved on all banks. The corresponding sharp transport assessment is positive on **4/12** at 1% in ordinary FP64. [Sharp Lean bound](../../scripts/replay_inputs/robust_write_gap/sharp/README.md) · [Outward replay and scope](../../scripts/replay_inputs/llama_score_geometry_commission/trained_bank_stability/sharper/outward/README.md)

### Frozen Llama on project-held MuSiQue

All four arms use the same 96 questions and two mirrored candidate orders. Support exact requires both gold paragraphs among the two highest marginal paragraph scores. Short answers are measured separately. NLL averages target tokens within questions and then weights the questions equally.

| Natural intervention | Support exact | Answer EM | Answer token F1 (%) | Answer NLL |
| --- | ---: | ---: | ---: | ---: |
| Stock | 3.65% | 0.00% | 22.318 | 2.33957 |
| Finite energy edit | 3.65% | 0.00% | 22.506 | 2.33546 |
| Rare-group mass held | 3.65% | 0.00% | 21.900 | 2.33605 |
| Equal-stock high-group mass held | 3.65% | 0.00% | 22.456 | 2.33504 |

The registered equal-stock minus rare-hold contrast is **+0.557 [−0.027,+1.295] F1 points** and **−0.00101 [−0.00460,+0.00234]** nats per answer token at 95% pointwise paired coverage. The support and EM contrasts are zero within the measured cohort. The low-stock-support and lexical-foil strata contain **4** and **21** questions. [All natural contrasts and HPG receipt](../../scripts/replay_inputs/llama_score_geometry_commission/held_natural/RESULT.md)

| Cross-source fitted arm | Held answer NLL |
| --- | ---: |
| Stock | 2.33957 |
| Matched affine | 2.33597 |
| Key-energy residual | 2.33934 |
| Explicit untied energy | 2.33819 |

The residual's held gain versus affine is **−0.003366 [−0.007310,+0.000602]** and versus stock is **+0.000228 [−0.000954,+0.001423]** with paired 97.5% intervals. Both upper bounds fall below the prespecified **+0.01** nats-per-answer-token practical threshold. The three fits resample the same 64 2Wiki groups on one frozen Llama head. [Sealed choices, matched effects and decision](../../scripts/replay_inputs/llama_score_geometry_commission/held_fit/RESULT.md)

### Ohio Census controlled fact binding

Untouched Llama-3-8B-Instruct reaches **569/864 (65.86%)** strict constrained option accuracy on 24 geometry-balanced engineering families. The factual and controlled assignments score **101/144** and **468/720**. The unrestricted exact first token is correct on **0/864**, and **0/24** complete families pass all 36 views. Every wrong constrained decision with a unique maximum chooses A. The registered engineering reference misses. [Exact metrics, figure and HPG receipts](../../scripts/replay_inputs/census_tract_population_source/ohio_engineering/RESULT.md)

On 24 outcome-disjoint Ohio counties, adding the fixed assistant prefix **Answer:** gives **864/864** strict and unrestricted first-token accuracy, including **720/720** controlled assignments and **24/24** complete families. The identical original user body under the old response convention gives **553/864** strict and **0/864** unrestricted accuracy. The digits-only prompt gives **0/864** exact canonical completions. The prefill improves strict menu accuracy by **36.00 [29.40, 42.59] points** in a paired pointwise county bootstrap. The comparison is specific to the frozen stock model and response interface. [Response formats, grade and figure](../../scripts/replay_inputs/census_tract_population_source/ohio_engineering/numerical_response/stock/RESULT.md)

On **48** prospectively reserved Texas counties, untouched Llama with the exact same assistant prefix gives **1,728/1,728** joint strict and unrestricted exact choices, **1,440/1,440** controlled assignments and **48/48** complete families. All four printed position strata pass the registered gate. The study uses supplied numerical options and one conditional next token. [Independent Texas protocol, results and receipts](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/stock/RESULT.md)

On another 24 Texas counties, all **864/864** stock views and layer-16 matched pairs passed. The registered matched target advantage was **+0.01009 [0.00123, 0.01895]** logits versus the **+0.25** gate. Two-way exact switches were **0/864** for both sites at layer 16. In the descriptive layer-8 full transplant, the target row switches both answers in **539/864 (62.38%)** pairs and the other changed row in **0/864**. [Paired causal discovery, exact grade and receipts](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/causal/native_residual/RESULT.md)

On **24 fresh Texas counties**, the fixed layer-8 match passes all **864/864** pairwise dose checks. Target minus other changed row is **+1.24906 [0.85365, 1.64446]** logits with a simultaneous paired interval. Literal swaps produce **410/864 (47.45%)** complete two-way switches at the target and **0/864** at the control. The first printed target gives **16.20%**, versus **54.63%–59.72%** at the other positions. [Independent dose-matched replication and receipts](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/causal/layer8_replication/native/RESULT.md)

In a separate **24-county** crossed-state experiment, editing only the layer-16 colon in **Answer:** moves the donor margin by **+4.66855 [3.99472, 5.34238]** logits in stock context and **+6.22143 [5.54759, 6.89526]** with the rest of the early-edited state present. Both menu and generic early-row controls are smaller, with all six simultaneous thresholds met. The colon alone yields **0/864** two-way switches. Restoring the stock colon returns both host answers in **61/518** established early switches, versus **0/518** for the menu. The remaining state carries **+18.13** of the **+24.35** logit full early effect when the colon stays stock. The controls copy one token each at native, unequal doses. [Crossed-state causal result, exact answer counts and verification](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/causal/propagation_native/RESULT.md)

Holding the layer-16 answer colon at stock on the same **24 Texas counties**, the 98-token prompt region moves the donor margin by **+13.216 [12.191, 14.241]** logits and the six-token assistant bridge moves it by **+2.163 [1.138, 3.188]** with the other region at stock. The interaction is **+2.746 [1.721, 3.771]**, simultaneous across eight effects. Exact donor switches are **112/864** for the prompt region, **0/864** for the bridge, and **241/864** for both. This repeated-role test uses unequal native displacement sizes. [Exact repeated-cohort partition and controls](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/causal/propagation_partition/RESULT.md)

Completing the eight exact states on the same **24-county** role makes the prompt–bridge interaction change from **+2.746 [1.957, 3.535]** logits with the stock colon to **−1.210 [−2.000, −0.421]** with the edited colon. The change is **−3.956 [−4.746, −3.167]** and stays similar after the generic early-row control. Colon plus prompt and colon plus bridge give **348/864** and **59/864** exact donor switches, and all three together give **518/864**. [Three-region intervention and verification](../../scripts/replay_inputs/census_tract_population_source/texas_prefill/causal/propagation_cube/RESULT.md)

On **24 independent Georgia counties**, the prompt–bridge interaction was **+2.619 [1.739, 3.500]** with the stock colon and **−1.136 [−2.016, −0.255]** with the edited colon. The adjusted change was **−3.658 [−4.539, −2.777]**. The three-region edit switched **444/864** pairs, versus **0/864** for the other-row control. [Independent Georgia replication](../../scripts/replay_inputs/census_tract_population_source/georgia_cube_replication/RESULT.md)

In a within-county crossover on the same **24 Georgia tables**, moving the target to row one raised the adjusted third-order interaction by **4.789 [4.262, 5.312] logits** relative to that county's mean over the three later positions. The stock reader remains correct on all **3,456** rotated inputs. [Crossover and independent grade](../../scripts/replay_inputs/census_tract_population_source/georgia_position_crossover/RESULT.md)

On the same Ohio format-development views, the empty prompt scores **846/864** strict choices within the space-prefixed letters with mean total inventory probability **\(2.38\times10^{-10}\)**. The fixed prefix raises those figures to **864/864** and **0.99999925**, with a gain of **+0.16409 [0.13848, 0.19650] nats** in conditional correct-letter log probability. Both prompt states and letter inventories were crossed, with exact replay of every previously observed native score and top token. [Conditional and unconditional metrics and readout geometry](../../scripts/replay_inputs/census_tract_population_source/ohio_engineering/numerical_response/readout_geometry/RESULT.md)

### Natural Questions matched write directions

On 16 development articles and three fixed late SiLU fits, the frozen Llama witness-bank score improves **+0.5020 [0.2190, 0.7850]** nats per supplied answer token for the full answer-informed write versus the in-span answer-informed write, and **+0.3394 [0.1819, 0.4969]** for the in-span answer-informed write versus the projected adapter write. The intervals are simultaneous and pair the same articles. Both answer-free projected-residual comparisons miss the registered threshold. FP32 finite responses agree with BF16 and diverge from the stock derivative on the answer-informed directions. This causal diagnostic uses supplied answer likelihood. [Design, aggregate and receipts](../../scripts/replay_inputs/nq_value_direction/stored_words/RESULT.md)

Shrinking the exact endpoints to **1/256** and **1/128** of their original size recovers normalized witness gains **1.44723** and **1.44710** against a derivative prediction of **1.44717**. At the original size the gain is **0.50124**, leaving **−0.94593 [−1.44108, −0.51328]** in a paired pointwise interval. The correct answer's logit loses **1.13905** units per target token per unit dose from the smallest to the original size. The log normalizer partly compensates. [Exact FP32 secants and curve](../../scripts/replay_inputs/nq_value_direction/stored_words/secants/RESULT.md)

The same 16-article terminal replay places the witness contrast’s gold-logit bend in the residual entering final RMS normalization. The full-versus-small edit change is **−1.13905 [−1.70681, −0.57128]** in observed signed gold-logit response and **−1.16343 [−1.73119, −0.59566]** when calculated through the stock RMS scale. The changing scale contributes **+0.02440 [−0.54336, +0.59216]**. Intervals are simultaneous 95% intervals paired by article. [Terminal replay, aggregate and source scope](../../scripts/replay_inputs/nq_value_direction/stored_words/final_rms/RESULT.md)

The upstream replay reconstructs this fixed-scale bend over decoder layers 17–32. The aggregate attention term is **−0.89216 [−1.49262, −0.29170]** and the MLP term is **−0.27126 [−0.87173, +0.32920]**. All four prespecified consecutive-group intervals include zero in the six-estimate simultaneous family. This replay tracks writes through one fixed gold-answer direction on the same engineering articles. [Upstream decomposition, exact grade and checked identity](../../scripts/replay_inputs/nq_value_direction/stored_words/final_rms/upstream_cuts/RESULT.md)

Across the 24 fitted trajectories, evidence-present likelihood improves substantially on 16 disjoint developmental articles. In the prespecified early contrast, the paired basis improves over marginal by **+0.04363 [0.02402, 0.06323]** for odd and **+0.04220 [0.02313, 0.06128]** for SiLU. Over the shuffled basis the corresponding effects are **+0.00522 [−0.00230, 0.01274]** and **+0.00859 [−0.00072, 0.01791]** nats per token. Both evidence-specific gates stay closed. The primary SiLU interaction lies inside the registered ±0.01 equivalence band. [Matched learning curves, all registered metrics and safe grade](../../scripts/replay_inputs/same_rank_write_descent/nq_source_intake/DEVELOPMENT_RESULT.md)

On **24 fresh Natural Questions articles** across three paired archived seeds, the protected fixed-dose edit reduces removed-view supplied-answer disturbance by **+0.07774 [0.02027, 0.13521]** in odd and **+0.07611 [0.01864, 0.13358]** in SiLU. Sensitivity to the witness removal improves by **+0.06573 [0.00826, 0.12321]** and **+0.07079 [0.01331, 0.12826]** nats per supplied answer token. Neither route clears the evidence-present noninferiority threshold against its angular sham. Descriptive forward KL on the entire removed-view vocabulary is higher for protected than sham in both signs and both routes. [Prespecified gate, predictive drift and independent receipts](../../scripts/replay_inputs/same_rank_write_descent/nq_source_intake/nuisance_weight_dose/EVALUATION_RESULT.md)

The exact removed-evidence KL replay on those **24 Natural Questions articles** assigns the larger protected-minus-sham shift to the distribution among other tokens for SiLU. Its other-minus-gold contribution is **+1.329 [0.053, 2.605] millinats/token**. The odd-correction route remains unresolved at **+1.257 [−0.019, 2.533]**. [Exact replay, simultaneous contrasts and Lean chain rule](../../scripts/replay_inputs/same_rank_write_descent/nq_source_intake/nuisance_weight_dose/gold_conditional_kl/RESULT.md)

### Historical reliability on later forecasting questions

On **190 day-14 HFC questions across 175 reviewed families**, team-method history weighting scores **0.43600 nats/question**, versus **0.43231** for equal-site pooling and **0.43177** for shuffled history. Both simultaneous paired intervals exclude the practical +0.005-nat improvement. Hindsight gains **0.30425** under the same site budgets. [Held controls and scope](../../scripts/replay_inputs/hfc_method_reliability/RESULT.md) · [Course chart](https://www.raulv.dev/KAM/forecast-history-transfer.html)

### Sparse decoder interventions on broader-data checkpoints

On three paired small-language-model checkpoints, a 16-coordinate first-block edit lowers development loss by **0.00512 [0.00280, 0.00797] bits per byte**. Compared with an equal-size, equal-norm high-energy edit, it gains **0.00550 [0.00108, 0.00809]** on congressional reports and **0.00594 [0.00102, 0.01037]** on Federal Register. Both held-source intervals against the untouched model and random edit include zero. [Protocol, figure, and Lean dose-ordering proof](SPARSE_DECODER_DELTA.md)

On **96 new fit-audit hosts**, the original gradient edit gains **+0.00236 [0.00093, 0.00382] bits/byte** over an equal-norm dense edit. Its gain over gradient-selected directions in random rotated bases is **−0.00107 [−0.00528, 0.00127]**. The joint advancement gate misses. [Matched strength, rotated bases, and dose curves](DECODER_BASIS_DOSE.md)

Across five saved checkpoints and **96 new fit-audit hosts**, the rotated gradient edit gains **+0.00254 [0.00099, 0.00487] bits/byte** over equally strong dense at 8,192 updates. The paired difference between its final and 256-update advantage is **+0.00293 [0.00072, 0.00538]**. The three earlier contrasts each include zero. [Checkpoint trajectories and Lean proof](DECODER_DIRECTION_TRAJECTORY.md)

A **fitted rank-16 spectral edit** on 96 additional fit-audit hosts beats the best rank-16 matched control by **+0.00444 [0.00240, 0.00658] bits/byte** at 2,048 updates and **+0.00458 [0.00280, 0.00643]** at 8,192. Both checkpoints clear all five simultaneous controls. [Geometry, controls, and Lean proof](DECODER_SPECTRAL_SUBSPACE.md)

On **64 source-held UKRI articles** (256 windows), the frozen rank-16 spectral edit improves final next-token loss by **0.01134 [0.00798, 0.01402] bits/byte** over unedited and **0.00585 [0.00423, 0.00765]** over the strongest equal-rank control. Both checkpoints clear all five controls. [Publisher transfer, source audit, and plot](DECODER_UKRI_TRANSFER.md)

In **recipient-only training** on three pairs, the spectral adapter trails rotated gradient by **0.00902 [0.00557, 0.01253] bits/byte** and unselected random by **0.01033 [0.00343, 0.01792]** at 256 updates. Its gain over unedited is **0.00360 [−0.00865, 0.01542]**. The preregistered gate misses. [Adapter learning curves, alignment, and proof](DECODER_RECIPIENT_ADAPTER.md)

On **96 additional fit-audit hosts**, the learned spectral write beats Haar by **0.00285 [0.00092, 0.00527] bits/byte** when the per-window norm is matched. Its gain over the rotated learned control is **0.00158 [−0.00048, 0.00379]**. The matched spectral donor-minus-learned effect is **0.00024 [−0.00293, 0.00375]**. [Write crossover and oracle proof](DECODER_WRITE_CROSSOVER.md)

A **recipient-only write-strength calibration** selected half-strength spectral writes in all three seeds. On **128 new fit-audit hosts**, this gains **0.00767 [0.00452, 0.01193] bits/byte** over raw spectral and **0.01315 [0.00811, 0.01671]** over unedited. All three calibrated basis comparisons cross zero. [Calibration, prefix fixture, and Lean proof](DECODER_CAUSAL_DOSE.md)

A **rank-16 recipient-predictable basis**, using calibrated strength, gains **0.00957 [0.00403, 0.01565] bits/byte** over unedited on **128 new fit-audit hosts**. It trails calibrated random by **0.00532 [0.00062, 0.01111]** under matched adapter training. [Results and whitened fit proof](DECODER_PREDICTABLE_READ.md)

In **warm joint pretraining**, the first-block rank-16 append gains **0.00071 [−0.00040, 0.00233] bits/byte** over no append at 1,024 matched updates across three seeds and 128 audit hosts. Capped and uncapped checkpoints match bitwise. Removing the first-block write costs **0.00201 bits/byte** descriptively. [Optimizer recovery, cap activity, and loss trajectories](DECODER_WARM_JOINT.md)

On **128 fresh fit-audit hosts**, the **same jointly trained write** gains **0.00249 [0.00105, 0.00349] bits/byte more in its original backbone** than in the matched no-append backbone. The no-append transplant gain is **−0.00034 [−0.00301, 0.00311]**, missing the transfer gate. [Write transplant, norm-matched sham, and Lean proof](DECODER_WARM_WRITE_TRANSFER.md)

A **write-source and receiving-stack crossover** on 128 more hosts attributes **0.00249 [0.00113, 0.00333] bits/byte** of marginal write gain to the jointly trained recipient. The source effect is **0.00000078 [−0.00001443, 0.00001040]** at matched tokenwise norm. [Crossover and Lean attribution proof](DECODER_WARM_STAGE_CROSSOVER.md)

An **eight-corner receiver crossover** on 128 additional hosts allocates **0.001463 [0.000428, 0.002078] bits/byte** of the increased write payoff to the base residual and **0.001027 [0.000648, 0.001320]** to later blocks. The final readout allocation is **0.000004 [−0.000002, 0.000010]**. [Receiver components, mixed-corner losses, and Lean proof](DECODER_WARM_RECEIVER_COMPONENTS.md)

After **2,048 matched warm updates**, the **paired first-block append** with the write off meets the −0.001 bits/byte fallback margin versus no append (**+0.00065 [−0.00078, 0.00211]**). With the write on, the gain is **−0.00005 [−0.00140, 0.00141]**. The joint gate misses. [Paired objective, trajectory plots, and Lean proof](DECODER_BRANCH_AWARE.md)

### Native older-context qualification on Canadian audit reports

On **16 dated audit reports and 8,192 target tokens**, untouched SmolLM2-1.7B perplexity is **5.36** with correct older context, **8.34** with short context, **6.83** after a same-report prefix swap and **7.69** after a different-report swap. Correct history gains **0.242 [0.144, 0.333] nats/token** over the same-report swap. [Native qualification, lexical baseline and exact source audit](CANADA_NATIVE_CONTEXT.md)

### Matched successor-memory read on older text

All **six dot and radial fits** selected **0% memory weight** on archived web validation. Both therefore match the short model at **8.34** perplexity on 8,192 Canadian targets, while full context reaches **5.36**. On 1,450 targets whose token occurs only in the older record span, perplexity is **26.74** for either selected reader and **6.12** for full context. The matched value-shuffle contrast is zero at the selected weight. [Diagnostic, visualization, and Lean proofs](CAUSAL_SUCCESSOR_READ.md)

On **49,152 archived validation targets**, the bank contains a matching token **59.92%** of the time and either learned top-16 shortlist contains it about **14.1%** of the time. The radial term changes the top address on **13.50%**. At fixed 2.5% weight, the radial reader adds **0.01992** nats/token of loss, the shortlist oracle reduces it by **0.00306**, and a bank-wide oracle reduces it by **0.20142**. [Coverage, readout ceilings, and fixed-dose certificate](CAUSAL_SUCCESSOR_READ.md#where-the-reader-lost-predictive-information)

### Address supervision at two matched-exposure ranks

On **23,680 validation targets from 160 hosts**, true address labels improve rank-64 radial top-16 coverage by **2.40 [1.22, 3.86] points** over next-token training and **3.34 [2.18, 4.69]** over shifted address labels. Selected-dose gains are **0.000037** and **0.000003 nats/token**, respectively, with intervals spanning zero. Both ranks and geometries miss the prespecified transfer screen. [Learning trajectories, held development cells, and Lean bound](ADDRESS_LEARNING_RANK.md)

### Receiver crossover with frozen addresses

On **23,680 validation targets from 160 hosts**, the 18-parameter factorized receiver with true-address inputs gains **0.000029 [−0.000393, +0.000515] nats/token** over untouched, **−0.000028 [−0.000159, +0.000089]** versus matched coupled, and **−0.000057 [−0.000526, +0.000484]** versus the shared-forward value rotation. The transfer screen misses. [Loss decomposition, learning curves, and Lean normalization proof](FROZEN_RECEIVER_CROSSOVER.md)

### Native context outside literal token support

On **2,193 Canadian audit targets** absent from the intact older prefix, full context gains **0.09796 [0.06274, 0.13866] nats/token** against short context and **−0.04984 [−0.11310, 0.01671]** against an equal-length same-report swap. Absent targets account for **5.94%** of the total full-context loss gain on the opened Canadian panel and **15.74%** on the opened web panel. [Stratified perplexity, matched substitutions, and plot](NATIVE_CONTEXT_SUPPORT.md)

### Correct context with shared target absence

On **1,502 Canadian** and **1,764 fresh UK** targets absent from all three older prefixes, correct history beats a same-report swap by **0.03617 [0.00275, 0.08549]** and **0.09143 [0.04728, 0.15384] nats/token**. It also beats an other-report swap in both panels. UK perplexity is **43.19** intact, **47.33** same report, **49.02** other report, and **48.51** short. [Matched support, source audit, and Lean bounds](MATCHED_PREFIX_ABSENCE.md)

On the same targets, conditional on the shared set of unseen tokens, intact context beats the same-report swap by **0.06582 [0.01921, 0.12941]** on Canada and **0.09314 [0.04326, 0.16894]** on UK text. This distributional change is outside what a scalar copy mixture can represent. [Vocabulary decomposition and proof](MATCHED_PREFIX_ABSENCE.md#the-native-model-changes-the-relative-odds-of-unseen-tokens)

### Latent values at frozen addresses

On **23,680 development targets**, all ordinary-loss latent heads calibrate to zero. The teacher-trained contextual head gains **0.000026 [−0.000111, +0.000191] nats/token** over untouched and **−0.000008 [−0.000041, +0.000018]** against its norm-matched value rotation. Projecting the true residual into the same span gains **0.00939** versus **0.13254** for full context. The transfer screen misses. [Training traces, controlled writes, and Lean log-odds proof](LATENT_VALUE_WRITE.md)

On the opened Canadian and UK report panels, the same locked teacher-supervised write has overall gains of **−0.000051** and **−0.000040 nats/token** versus untouched short context. Its conditional effects versus norm-matched rotated values have intervals spanning zero on both. [Opened-panel replay](LATENT_VALUE_WRITE.md#locked-replays-on-the-opened-reports)

### Native older-context access by layer group

Middle-plus-late access recovers **82.4%** of the full ordinary NLL gain on 8,192 Canadian tokens and **77.9%** on 8,192 UK tokens. For targets absent from intact and swapped history, middle-only access improves conditional NLL against the same-report swap by **0.03927 [0.02457, 0.07012]** and **0.04496 [0.02259, 0.08047]** nats/token. Early-only access raises ordinary loss substantially. All-open and all-closed endpoints match their native states bitwise. [Layer factorial, state geometry, and Lean invariance proof](LAYER_CONTEXT_RESTORATION.md)

### Same-size write after block 12 versus the final state

On **23,680 development targets from 160 hosts**, every middle write selected zero strength. The matched final writes also showed no mean gain. A rank-32 teacher projection at half strength gains **0.000277** after block 12 and **0.006402** at the final state versus **0.132545** for native full context. Restoring exact block-12 states at the scored positions gains **0.02239**, while restoring the whole recent window costs **2.08909** with later access closed. [Placement, footprint, learning trajectories, and Lean proof](RECEIVER_SITE_COMPARISON.md)

In a frozen state-by-access crossover on the same development panel, reopening later access changes the exact whole-window middle-state gain from **−2.08909** to **+0.13254 nats/token**. The same access switch gains **0.05834** with untouched short-context middle states. The ordinary interaction is **2.16329 [1.84799, 2.60480]**. [Six-cell crossover and shared-unseen effects](RECEIVER_SITE_COMPARISON.md#the-same-middle-states-need-compatible-downstream-access)

### Query-shared older records in later layers

With one **64-record set per query and layer**, shared cosine selection retains **84.0%** of unrestricted later-layer NLL gain on 23,680 web development targets, **92.2%** on 8,192 Canadian targets, and **89.6%** on 8,192 UK audit targets. Headwise dot at 64 per head reads **482** distinct positions per web query and layer on average. At fixed last-layer addresses and weights, rotating shared values costs **0.01744 [0.01338, 0.02195] nats/token**. [Matched budgets, value rotations, and Lean output bound](COMPACT_LATER_KV.md)

On **8,192 fresh Audit Scotland targets**, shared 64 gains **0.22690 [0.14761, 0.31804] nats/token** over short, retaining **92.1%** of unrestricted later attention's gain. On 2,263 older-absent targets its conditional gain over short is **0.01567 [−0.00473, 0.03554]**. It misses the joint transfer criterion. The fixed last-layer value rotation costs **0.01155** ordinary and **0.01497** conditional nats/token, with both intervals above zero. [Held result, source seal, and matched controls](COMPACT_LATER_KV.md#held-transfer-to-audit-scotland)

### Fixed storage across recent queries

A **6 MiB**, 64-record-per-layer prefix-only bank recovers **22–27%** of unrestricted later-layer ordinary prediction gain across web and three opened report panels. Dynamic shared selection touches **517–556** distinct older positions per layer across a recent window. On web, choosing the fixed bank using the first 128 recent queries gains **0.01331 [0.00926, 0.01787]** over prefix-only voting. Even future-informed fixed selection trails dynamic selection on web and Scottish text. [Packed storage, value controls, and query-demand tests](FIXED_KV_BANK.md)

### Refreshing older attention records

On opened web and Audit Scotland, the 32-query archive-backed refresh recovers **51.8% / 36.5%** of unrestricted later-layer ordinary gain, versus **27.4% / 21.9%** for fixed 64. Older-absent gain over the fixed bank is **+0.00920 / −0.00411 nats/token**. The **5.95 MiB** archive-free centroid refresh worsens both metrics and misses the web gate. [Perplexity, value intervention, storage and Lean identities](KV_BANK_REFRESH.md)

### Key–value moments at fixed older-state storage

At **5.91 MiB**, the rank-one moment arm improves ordinary next-token loss by **0.00359 / 0.00837 nats/token** over the same 32 centroids on opened web and Scottish audit reports, and by **0.00372 / 0.00704** over shuffled value factors. It trails the **6.00 MiB** exact-64 bank by **0.01503 / 0.04078** and misses the preregistered web gate. [Head geometry, paired intervals and Lean update law](KV_MOMENT_GEOMETRY.md)

### Older attention share versus older value read

Restoring the exact older read gains **0.03307 / 0.11122 nats/token** on ordinary prediction on opened web and Audit Scotland, versus **0.00161 / 0.00242** from restoring the share of attention on older text. The paired value-over-share advantage replicates with deterministic GPU reductions. Both repairs use the old archive. Dropping the two largest final-layer geometric outliers has unresolved ordinary prediction effects. [Causal comparisons and Lean proofs](KV_MASS_VALUE_CROSSOVER.md)

### Routing between old groups versus reading within them

At the same estimated share of attention on older text, exact group routing improves ordinary loss by **0.01566 / 0.04377 nats/token** on opened web and Scottish audit reports, versus **0.00292 / 0.00381** for an exact read within groups. The interaction from both repairs is positive on both panels. Oracle routing alone is near the 64-record baseline. [Paired results, projected geometry and Lean proof](KV_CLUSTER_ROUTING.md)

### Two prototypes per older group

At **5.91 MiB**, the symmetric packet improves ordinary loss by **0.00148 / 0.00413 nats/token** over the earlier rank-one packet on opened web and Scottish audit reports and trails exact64 by **0.01321 / 0.03673**. At fixed native queries its routing divergence falls by about **32%** on both panels, while the model recovers about **9%** of the available exact-routing gain. The symmetric and unequal packets both miss the web gate. [Paired results, geometry and Lean proof](KV_TWO_PROTOTYPES.md)

### Selective old-group routing repair

Replacing routing in **8 of 32 heads per query** recovers **71% / 74%** of ordinary full-repair gain on opened web and Audit Scotland when heads are ranked by archive displacement. The packet-only selector recovers **42% / 41%**, and its same-rate advantage over the cyclic control is unresolved. Both repairs use the archive. [Paired comparisons, feature strata and Lean proof](KV_SELECTIVE_ROUTING.md)

### Exact records plus residual centroids

The **5.91 MiB** mixed bank improves ordinary loss over centroid-only by **0.00526 / 0.01776 nats/token** on opened web and Scottish audit reports, but trails 64 exact records by **0.00932 / 0.02283**. The geometric leverage rule's prediction contrast with age-and-group-matched popularity remains unresolved. [Predictions, allocation geometry and Lean proof](KV_MIXED_MEMORY.md)

### Exact-slot share and bounded append

The **48-exact/15-summary** mixture is the strongest hybrid on both opened panels, trailing exact64 by **0.00227 / 0.01053 ordinary nats/token** on web and Audit Scotland. The web interval misses the advance margin. Streaming a fixed FIFO policy matches its batch construction within **0.00053** ordinary nats/token, while FIFO trails prefix-voted retention by **0.00881 / 0.02545**. [Paired results, memory accounting, and Lean proofs](KV_EXACT_SHARE.md)

### Causal admission to a bounded older bank

Persistent attention improves ordinary loss versus FIFO by **0.00796 / 0.02817 nats/token** at 767 older tokens on opened web and Scottish audit reports. Latest-chunk attention also improves over FIFO. The persistent rule misses the advance criterion because its web advantage over latest-chunk attention remains unresolved. Retention decisions use resident records, summaries and arriving chunks. [Both history lengths, paired comparisons and Lean checks](KV_CAUSAL_ADMISSION.md)

### Learning retention preference from matched record swaps

On **360** audit pairs from **171** disjoint web hosts, the attention-trained head predicts attention preference at **75.3%** balanced accuracy and token-loss preference at **50.7%**. Utility training reaches **51.7%** balanced accuracy and misses the paired loss gate. Across the same suffix halves, signs agree **81.4%** for attention and **48.3%** for token-loss utility. [Matched learning curves, intervention scope and Lean proofs](KV_RETENTION_LEARNING.md)

### Query-conditional retention utility

On **46,080** FP32 token-pair outcomes across **171** audit hosts, a matched head given the scored query has **+0.000011 [−0.000062, +0.000083] nats/token** against the admission-query head and misses the gate. The same fixed counterfactuals give **0.00614** of per-token oracle headroom versus **0.000734** if the oracle must use the same record throughout each suffix. [Training curves, oracle scope and readout decomposition](KV_QUERY_UTILITY.md)

### Target-free readout and matched residual direction

On **46,080** matched FP32 outcomes across **171** audit hosts, short-context expected gain over pair attention is **+0.000103 [−0.000225, +0.000359] nats/token**. Short-context top-token errors carry **73.5%** of hindsight headroom. Scored using the observed target, the actual finite residual direction gains **+0.000741 [0.000521, 0.000966]** over a realized-norm-matched rotation. [Target-free and finite-dose audits](KV_TARGET_FREE_READOUT.md)

### Longer causal reference for fixed memory swaps

On **23,040** web targets from **171** hosts, the native 639- or 1,023-token reference improves perplexity from **9.223 to 8.267** versus a 256-token reference of the same frozen model. For the same two candidate K/V swaps, the full long-context expectation gains **+0.000548 [0.000254, 0.000950] nats/token** over short expectation and **+0.000651 [0.000414, 0.000887]** over current pair attention. Long top-eight recovers **2.91 [1.63, 5.35] percentage points** more oracle-weighted coverage. With the same short-context weighting rule on both eight-token lists, the choice gain remains uncertain. This experiment uses access to both counterfactual branches. [Longer-reference report and formal weight threshold](KV_STRONG_REFERENCE.md)

On **8,192** independent New Zealand public-audit targets from **16** report groups, the frozen rule gains **+0.001192 [0.000947, 0.001444] nats/token** over short expectation and **+0.001195 [0.000823, 0.001579]** over pair attention. The matched short-weight shortlist comparison gains **+0.000182 [0.000038, 0.000327]**, with report-paired simultaneous intervals. This clears both prespecified transfer comparisons. [Held aggregate](kv-strong-reference-nz.json)

### Compact student for long-context memory preferences

On **23,040** held web targets across **171** hosts, the full-budget compact student gains **+0.00001449 [0.00000203, 0.00002813] nats/token** over pair attention and **+0.00000965 [−0.00000130, 0.00002111]** over the same-size short-teacher student. It captures **2.2%** of the full long teacher's gain over attention and misses the joint advance criterion. Agreement with the long teacher stays near chance on calibration. [Learning curves, geometry and formal observation bound](KV_COMPACT_STUDENT.md)

### Local residual direction for memory choice

On the same **23,040** web targets from **171** hosts, the long-teacher rank-16 direction student gains **+0.00001484 [−0.00000265, +0.00003327] nats/token** over pair attention and **+0.00000329 [−0.00001317, +0.00001927]** over a norm-matched rotation. The layer-specific basis retains **59.17%** of displacement energy on training hosts, **16.64%** on calibration hosts, and **8.37%** on held web hosts. The selector misses its advance criterion. [Matched results, visualization, and Lean witness](KV_LOCAL_DIRECTION.md)

### Causal readout outside the rank-16 displacement basis

On the frozen web and New Zealand report panels, amplified equal-dose BF16 interventions favor the discarded over retained directions by **+0.000521 [0.000321, 0.000740]** and **+0.000361 [0.000166, 0.000543] nats/token**, respectively. At the original dose with an FP32 suffix, the discarded direction recovers **95.9% / 95.2%** of hindsight utility against **14.4% / 25.9%** for retained rank 16. Both comparisons use the observed token to score the local effect. BF16 and FP32 exact endpoint preferences agree on **51.4% / 50.3%** of pairs. [Matched intervention results and numerical controls](KV_CAUSAL_SUBSPACE.md)

### Precision of exact memory-preference labels

On **46,080 web pairs** and **16,384 New Zealand report pairs**, no
single suffix precision upgrade resolves preference agreement from
the BF16 extreme. Independent residual round trips in otherwise
wide arithmetic give **53.68% / 53.44%** agreement with fully wide
ordering. Applying the same base-branch rounding error to each
alternative raises agreement to **97.53% / 97.50%** at identical
base-branch next-token scores. Crossed precision choices have no
resolved ordinary NLL gains on these panels. [Precision factorial,
shared rounding, and formal margin stability](KV_PRECISION_LOCALIZATION.md)

### Learning from stable memory-preference labels

Shared-rounding supervision raises training agreement in the strongest
FP32-margin decile from **61.81% to 75.92%**. On a new **8,192-target**
USDA report holdout, the frozen reader gains **+0.00003070
[0.00000371, 0.00005920] nats/token** over pair attention and
**+0.00002328 [−0.00000025, +0.00005003]** over the equal-rank
independent-rounding learner. The joint criterion does not pass.
On the same fresh source, shared-rounding label agreement with FP32
is **96.69%** versus **53.80%** with independent rounding.
[Learning curves and source-disjoint evaluation](KV_STABLE_LABEL_LEARNING.md)

### Decomposing the memory choice into forecast and effect

On the fixed short-context top-32 support, a full causal forecast
with exact memory effects gains **+0.000467**, **+0.000787**, and
**+0.001003 nats/token** over the short forecast on web, New Zealand,
and USDA text, with all paired lower bounds above zero. Restoring
the omitted vocabulary contributes another **+0.000144**,
**+0.000249**, and **+0.000317**, respectively. The learned effects
have near-zero held correlation with the actual per-token changes.
The composed compact reader clears neither the joint held gate
nor a matched gain over the scalar reader.
[Forecast and effect factorial](KV_FORECAST_EFFECT.md)

### Full-residual transport before the downstream suffix

Across web, New Zealand and USDA panels the shared-label calibrated
full local direction reaches effect correlations of **0.349 / 0.314 /
0.361**, versus **0.109 / 0.043 / 0.059** for energy rank 16. The
full-suffix finite-difference reference reaches at least **0.9997**.
The local reader misses the next-token gate and trails pair attention
on USDA by **0.000352 [0.000135, 0.000586] nats/token** with the
320-token forecast. The same held label-precision comparison changes
little. [Magnitude-controlled geometry and paired loss](KV_LOCAL_TRANSPORT.md)

### Downstream depth of a fixed memory swap

On held web hosts and independent New Zealand and USDA reports, four
block completions give 57.26%, 55.12%, and 53.57% sign agreement with
the final wide 320-token forecast readout. Excluding windows completed
at step four gives 51.51%, 51.13%, and 50.09%. With one block remaining,
pooled effect correlations are 0.647, 0.663, and 0.619 while sign
agreements are 52.93%, 52.44%, and 51.04%. Both partial replay schedules
leave BF16 next-token loss gains over pair attention unresolved. A
trained rank-four local correction also misses the routing gate.
[Protocol, result, and Lean verification](KV_DOWNSTREAM_DEPTH.md)

### Bounded recurrent forecast at the 256-to-320-token boundary

A projected mean, fixed decay, matched GRU, and signed-product cell
scan the same 64 earlier tokens with 32 state coordinates and fixed
top-32 forecast support. All 12 paired fits choose initialization on
calibration KL. On 23,040 web tokens and 8,192 tokens each from New
Zealand and USDA reports, neither recurrent arm clears the held
next-token or teacher-KL gate. At initialization the signed cell
uses more effective covariance dimensions on every source. This
geometric difference does not yield better predictions. The 320-token teacher
still gains 18.67, 39.33 and 31.41 millinats per token when confined to the
same output support and mass.
[Experiment, learning curves, and proofs](KV_BOUNDED_FORECAST.md)

### Query-conditioned read of a bounded old state

Matched additive and product readers use the same 32-coordinate GRU,
short query, and candidate embeddings. Three paired seeds cross
both readers and query-only controls with direct NLL and teacher KL.
All direct fits select initialization. The trained product loses
1.36 and 0.92 millinats per token on web and USDA, with an
unresolved gain in New Zealand. The measured interaction matches
the Lean formula, and its history effect has near-zero cosine
with the teacher correction. A teacher-fitted static direction
fails to improve prediction in the later half of the same windows.
In the follow-up, eight independently addressed records do not
improve over uniform pooling or short-only correction on any source.
[Training curves, held interventions, and Lean proof](KV_QUERY_READ.md)

### Causal access to the older 64 tokens

On held web, New Zealand, USDA and UK NAO, middle-only and late-only
access each improve 128-position next-token loss over no access and
the same-band cross-source sham. Early-only access costs 2.17–3.07
nats per token. At eight fixed positions per window, direct access by
the scored query beats a swapped prefix on all four sources.
Allowing the other recent queries access helps further with direct
access already present in three sources. The path interaction is
large under the original masks. The first-key rescue removes 98–99% of the early-only
penalty with identical visible-key count to the matched controls.
With key 0 held available, direct access to the remaining history
improves ordinary loss on all three original panels. Opening the
indirect path alongside direct access adds gain on NZ and USDA.
[Layer masks, row interventions, and independent replication](KV_CONTEXT_ACCESS.md)

### Exact older content at four- and sixteen-key budgets

With the first key protected, native contextual ranking of four
content keys per head preserves 95–97% of the full next-token
loss gain on web, NZ, USDA, and UK NAO. All four beat matched
random allocation. The headwise union is 31–32 per query and
62–63 per layer across a window. One changing cross-head set of
four preserves 87–90% of the full gain. Fixing a set of four for
the window preserves 22–45%. Greedy value reconstruction improves
local geometry while ordinary-loss differences remain unresolved.
[Exact views, union sizes, and Lean proof](KV_CONTENT_KEYS.md)

### Learned low-rank contextual routing

A covariance-weighted rank-16 projection of native query and key
scores retains 78.0% of native top-four identities and 94.7% of
their normalized attention mass on disjoint calibration hosts.
The protected four-key reader improves next-token loss over
first-key-only and matched random on four held panels and separate
NASA technical-audit text. The stricter 2 millinat loss margin
versus full-rank four fails on NZ, UK, and NASA. On the original
four panels, matched rank-16 PCA differences remain unresolved.
[Rank calibration, held prediction, and independent transfer](KV_ROUTING_RANK.md)

### Matched linear and nonlinear older-key ranking

Both architectures start from the same weighted basis and match
rank, parameter count, examples and optimization budget across
three seeds. Rank 16 selects initialization in all six fits,
with identical held losses. Rank 8 selects step 32 and improves
over its weighted basis on web, NZ and USDA. Nonlinear versus
matched linear remains unresolved on web, NZ and UK and loses
0.21 [0.02, 0.43] millinats per token on USDA. Calibration
removal of nonlinear gains changes 1.69% of query–head shortlists.
Calibration causal swaps separate a costly early rank-one edit
from near-cutoff changes. A suffix-gradient diagnostic predicts
nearly all cutoff signs at the two tested later blocks.
[Trajectories, held loss, gain ablation, and Lean](KV_LEARNED_MARGIN.md)

### Causal credit for the fourth older key

A privileged cutoff policy using the observed target gains
9.98 [8.26, 11.81] millinats per token on calibration versus
native rank four. The matched edit sham gains 0.02
[−0.12, 0.17]. Learned signed-credit fits mostly choose bypass.
All held rank-16 gains versus native and matched learned
controls remain unresolved on four independent-source panels.
Target-free dense teacher credit improves calibration KL,
with ordinary gain over native four unresolved.
The unchanged dense teacher rule improves held ordinary loss on
web and USDA, with unresolved results in NZ and UK NAO.
[Cutoff rollouts and Lean identities](KV_CUTOFF_CREDIT.md)

### Continuous fourth-slot value correction

With attention weights held fixed at the edited block, the adaptive
blend reduces local head reconstruction error 7.0–8.4% at block 15
and 5.0–6.1% at block 23 versus the native read. It gives no
confirmed held next-token gain over native and loses 0.085
[0.007, 0.168] millinats per token on UK NAO. The matched
sham comparison is positive on New Zealand alone.
[Fixed-mass intervention and proof](KV_FIXED_MASS_VALUE_BLEND.md)

### Information geometry of older reads

The same eight development windows and 925 target positions per
fit show that older-read interventions can move predictions and
increase observed loss. Across the three signed fits and four
checkpoints, the largest transformed gain is **0.04386**. The
sufficient **2/3** bound makes each fixed-key strict rank region a
smooth-coordinate preimage of its linear counterpart. The
development probe has no independent-source performance estimate.
[Worked derivation, probe, and checked theorems](RETRIEVAL_INFORMATION.md)

### Older-key access during matched warm continuation

Across three paired seeds and five frozen source panels, the
four-key linear model misses its superiority gate against
recent-only and static four. The matched signed head misses its
held gain gate over linear. Removing old reads from the trained
linear arm costs **0.02476–0.03005 bits per byte** on four panels
and improves loss on books. The separately trained recent-only
arm has lower loss point estimates than the linear arm on all
five panels. [Held results, uncertainty, and learning geometry](OLDER_READ_CONTINUATION.md)

### Entropy-based allocation at fixed read spend

A calibrated last-layer zero/four policy driven by entropy and the
ranking margin gives higher mean held loss than fixed two on each
of five sources and both three-seed reader families. A hindsight
policy improves on fixed two by **19.57–39.58 millinats per token**
at the same count, with all simultaneous intervals above zero.
[Matched budget, calibration, and held uncertainty](ADAPTIVE_OLDER_READS.md)

### Single-read transfers around fixed two keys

On 64 separate calibration hosts, the equal-budget score-only
allocator gains **0.010** and **0.037 millinats per token** in
linear and signed readers, with paired intervals including
zero. Hindsight gains **6.936** and **6.950** at the same read count.
The fitted rule misses the gate for an external evaluation.
[Allocation argument, results, and Lean checks](MARGINAL_READ_TRANSFERS.md)

### Evidence writes and predictive training directions

A frozen recent-only reader gains **0.443–1.518 millibits per
byte** from a learned additive write across three calibration
seeds. The raw two-key version has worse point estimates in
all three. Conditional products and wrong-evidence KL miss
their matched gates. A predictive-gradient basis captures
**94.2–96.7%** of audit gradient energy, and ordinary PCA
captures **95.4–97.2%** and gives slightly larger one-step gains.
[Calibration, weight geometry, shams, and Lean checks](EVIDENCE_SELECTIVE_WRITE.md)

### Matched context-only and evidence writers

On 128 calibration hosts, the split writer improves by **2.777
[0.904, 4.894] millibits per byte** with authentic over matched
wrong evidence. Its own no-evidence version still wins by **1.661
[0.393, 2.919]** at the final checkpoint. A separate-host residual
test reduces measured context–evidence covariance by over 12×
without beating the equal-parameter context-only arm.
[Writer controls, evidence ablations, and residualization](SPLIT_EVIDENCE_WRITE.md)

### Native QMSum older-evidence use

Frozen Mistral-7B-Instruct-v0.3 on 19 official test groups
loses **0.508 [0.355, 0.667] nats per reference token** more
when annotated evidence is erased than when an exact-length
nearby sham is erased. The paired estimate is positive in
Academic, Committee and Product. This is a controlled reference
likelihood result, separate from summarization accuracy and
small-writer transfer. [Validation gate, held results, and tokenizer audit](QMSUM_NATIVE_EVIDENCE.md)

### Native QMSum rank-16 state restoration

The full intact prediction state exactly restores the reader and
gains **0.711 nats per reference token** over evidence erasure on
the held QMSum groups. Rank-16 evidence PCA retains **19.38%** of
squared state displacement and loses **0.098 nats per token**.
The signed predictive basis loses **0.418 nats per token** and
trails both same-rank controls. The intact paired state supplies
the diagnostic edit. [State restoration and paired controls](QMSUM_STATE_RESTORATION.md)

### QMSum access and finite-strength restoration

Adding annotated older content to a recent-only reader recovers
**0.457 [0.348, 0.566] nats per reference token**, 15.1% of the
intact-context gap. On the previously opened 19 groups, the
signed rank-16 write gains **0.085 [0.065, 0.104]** at quarter
strength and loses **0.418 [0.183, 0.718]** at full strength.
The exact log-partition decomposition accounts for the reversal.
[Matched access and dose analysis](QMSUM_ACCESS_AND_DOSE.md)

### QMSum predictive trust region

A locked, target-free KL cap on a fixed rank-16 state write improves
reference loss over a fixed dose by **0.0436 [0.0162, 0.0696] nats
per token** across 12 validation groups. Its advantage over the
fit-strength-matched state-norm cap is **0.0168 [−0.0027, 0.0380]**.
The gate requiring both advantages misses. This diagnostic uses a
privileged paired direction and scores teacher-forced predictions.
[Trust-region controls and derivation](QMSUM_PREDICTIVE_TRUST_REGION.md)

### QMSum learned evidence writer and Fisher updates

On **15 archive-disjoint groups with 973 targets**, damped Fisher updates
improve held reference loss over fixed-rate Adam by **0.217–0.267 nats
per token** across four fixed-rank writers at 20 updates. Fisher uses
more forward evaluations and curvature solves. Under Adam, adding a
separate evidence branch improves over the context-only writer by
**0.085 [0.062, 0.110]**, while its authentic-over-sham gain is
**0.004 [−0.018, 0.027]** and the unmodified reader with automatic
retrieval leads by **0.158 [0.048, 0.272]**. The coordinate-product
interaction loses to the additive split by **0.064 [0.049, 0.081]**.
Both registered evidence-use gates miss.
[Matched architecture, optimizer and sham results](QMSUM_LEARNED_WRITER.md)

On the already opened commissioning groups, equating predictive KL
movement reduces the Fisher gain over Adam to **0.004 [−0.017, 0.023]**
for evidence-only and **0.007 [−0.006, 0.020]** for additive split.
Context-only retains **0.030 [0.016, 0.046]**. This exploratory replay
matches output movement, with the original training budgets unchanged.
[Matched predictive movement](QMSUM_LEARNED_WRITER.md#does-fisher-learn-a-better-direction-at-the-same-predictive-movement)

### MeetingBank native transcript evidence

The aligned deletion penalty over matched deletion is **0.984
[0.710, 1.274] nats per reference token** on **24 Seattle meetings**
and **1.056 [0.810, 1.299]** on **32 held Boston and Long Beach
meetings**. Aligned-only access alongside the recent 512 tokens
beats matched restricted access by **0.448 [0.288, 0.626]** on the
held cities. The fixed 512-token lexical reader gains **0.315
[0.178, 0.488]** over recent-only while recovering **14.3%** of the
aligned segment on average. This is frozen-reader reference
likelihood on a city-disjoint, constructed agenda-query task.
[City results, paired controls and figure](MEETINGBANK_NATIVE_EVIDENCE.md)

### QMSum context-anchored writer

On **15 QMSum development groups with 973 reference tokens**, adding
the context KL penalty reduces sham predictive movement by **0.0193
[0.0145, 0.0237] nats per token** in all groups. The aligned read
gains **−0.0004 [−0.0078, 0.0068]** over the same writer's sham and
loses **0.2160 [0.0041, 0.4345]** to the unmodified aligned reader.
The matched architecture gate misses.
[Training trajectories and oracle-address controls](QMSUM_ANCHORED_WRITER.md)

### QMSum paired evidence geometry

On **15 previously scored development groups**, the full-state probe
orders **73.2% [63.3%, 82.7%]** of aligned/sham pairs. A 32-coordinate
supervised projection orders **65.6% [55.3%, 75.4%]**, while the
corresponding writer's aligned-over-sham reference gain remains
unresolved. At equal per-token predictive KL, projecting the raw evidence
direction into the existing rank-16 output span lowers gain by
**0.230 [0.157, 0.306] nats per reference token**. All three input
projections also lose to raw at matched KL.
[Matched rank and movement controls, with Lean proof](QMSUM_PAIRED_GEOMETRY.md)

### QMSum native-direction bypass

With a shared **33-parameter** gate, preserving the frozen reader's
native evidence direction improves reference loss by **0.537 [0.411,
0.674] nats per token** over the rank-16 projected path on **15
previously scored development groups**. The native path's aligned-over-sham
gain is **0.323 [0.197, 0.457]**. Its advantage over the unmodified
aligned reader is **−0.041 [−0.108, 0.015]**, and the joint advancement
gate misses. [Matched gate, branch removal and direct-reader controls](QMSUM_NATIVE_DIRECTION_BYPASS.md)

### QMSum paired Fisher optimizer

On **15 reused development meetings with 973 reference tokens**, a
weighted paired-Fisher step improves reference loss by **5.150
[3.514, 7.020] millinats per token** over Adam at equal fitting KL.
It trails ordinary Fisher by **0.482 [0.270, 0.700]** and the
pair-shuffled control by **0.355 [0.179, 0.530]**. The single-update
advancement gate fails at all three step sizes.
[Paired curvature decomposition and matched controls](QMSUM_PAIRED_FISHER.md)

### WikiSQL directed fact-edit supervision

On **16 reused families × three frozen checkpoints**, correct-edit
labels and shuffled edit labels both get **36/48** complete mirrored
quartets right. Same-answer labels get **35/48**, protected gets
**34/48**, and full Flash gets **37/48**. Correct-edit labels lose
**0.016 [0.003, 0.032] logits** in mean gold margin versus same-answer
labels. The learned correction misses its advancement rule.
[Matched labels, coefficient norms and family intervals](WIKISQL_FACT_SUPERVISION.md)

With answer-informed per-family coefficients and the same frozen readers,
moving the edit after the options begin gains **0.005 [−0.025, 0.042]
logits** on the weakest answer over matched question rows. Splitting the
placement gains **0.067 [0.029, 0.112]** over protected in exact replay.
Its linear surrogate predicts **0.139**. The option-only advancement
gate misses. [Oracle diagnostic and formal scope](WIKISQL_CORRECTION_HEADROOM.md)

Exact dense attention in blocks 9–16 improves the weakest answer by
**0.318 [0.089, 0.593] logits** over protected and scores **37/48** strict
quartets. Switching only suffix queries in that band gains
**0.351 [0.064, 0.730] logits** over the equal-width prefix control.
The nominated band fails the irrelevant-edit drift limit.
[Exact attention replacement](WIKISQL_BAND_REACH.md)

### QASC two-fact interaction

On a **96-question fact-disjoint validation panel**, a frozen reader
scores **65.6%** with neither fact, **82.3% / 86.5%** with either fact
alone, and **88.5%** with both. Both-fact accuracy gains over each
single read have paired intervals crossing zero. The authentic
log-odds interaction is **−5.681 [−7.972, −3.498]**, versus
**−0.372 [−1.501, 0.707]** for an alternate-text factorial. Input
positions and length are exact across all interventions. The positive
interaction gate misses. This is supplied-evidence verification on a
selected validation panel.
[Eight-choice accuracy, matched shams, and Lean proof](QASC_EVIDENCE_INTERACTION.md)

### Dry Bean complementary reports

On **112 disjoint measurement quartets, 448 target trials**, the frozen
reader's joint accuracy is **29.2%** with rounded measurements and
**36.4%** with explicit category codes. The joint coded prompt beats
separate-report additive recombination by **4.0 points [1.1, 6.9]**.
Neither joint prompt beats the exact **50%** single-report ceiling.
Subtracting the no-report scores on these opened quartets raises
coded accuracy another **4.9 points [1.8, 8.0]**.
[Physical measurements, exact matched layouts and Lean derivation](COMPLEMENTARY_EVIDENCE_QUARTETS.md)

### Ordinary prose native-read mixtures

Across **three checkpoints and 128 previously evaluated hosts**, the
learned probability mixture improves ordinary loss over the
unmodified older-enabled reader by **1.514 [0.246, 3.320] millibits
per byte**. Against the local-only reader its gain is **−0.026
[−0.204, 0.214]**, and against the matched logit mixture it is
**−0.014 [−0.033, 0.004]**. The authentic-over-sham comparison is
uncertain. The joint advancement gate misses.
[Matched likelihood comparison and per-token loss proof](NATIVE_MIXTURE_PROSE.md)

### Older-read endpoint opportunity and learned selection

On **128 prose development hosts across three checkpoints**, the
older-enabled prediction helps **46.3%** of positions. Using it
always loses **1.540 [0.097, 3.495] millibits per byte**.
The hindsight best quarter gains **7.401 [6.124, 8.841]**;
no inference-visible selector beats local under the matched gate.
Source-disjoint endpoint replay gives hindsight quarter gains of
**12.666 [11.760, 13.958]** on **32 books** and **8.539
[7.334, 10.177]** on **32 federal documents**. Hindsight sees the
target token, and learned selection was evaluated only on development.
[Ordinary-loss decomposition, policy controls and Lean proof](OLDER_READ_OPPORTUNITY.md)

### Ordinary prose causal successor keys

On **128 development hosts across three checkpoints**, selecting
historical successors instead of native top-two keys raises
correct-token containment from **19.1% to 32.3%**, a gain of
**13.17 points [11.92, 14.48]**. Correct-token attention mass
changes by **−0.09 points [−0.39, 0.32]**, and ordinary likelihood
remains worse than local by **1.281 [0.155, 2.892] millibits per byte**.
An oracle that increases mass on the same correct-token keys while
preserving total older attention also fails to beat local. The
registered joint recovery and likelihood gate misses.
[Matched key and weight interventions](CAUSAL_SUFFIX_VALUES.md)

### Explicit token-value receiver on chronological prose

With identical older keys, a six-parameter token-value mixture beats
local, a matched contextual mixture, its fit-selected constant,
and its different-document sham. The frozen backbone is shared.
With **18 federal documents** and **20 NASA releases**, the primary
receiver improves local next-token likelihood by **0.206 [0.098,
0.384]** and **0.080 [0.056, 0.107] bits per byte**, respectively,
across three paired checkpoints. The planned uniform-vote receiver
gains **0.250 [0.124, 0.452]** and **0.115 [0.085, 0.146]**.
Both clear the chronological transfer gate. End-to-end pretraining
and classical task accuracy are separate evaluations.
[Matched receiver and sham controls](EXPLICIT_TOKEN_VALUE.md)

### Token receiver learning and information decomposition

Candidate-set membership accounts for **76–86%** of the uniform receiver's
gain across archived development, federal, and NASA prose. Learning how
much to sharpen the votes adds **6.53**, **11.72**, and **10.37**
millibits per byte over uniform votes, respectively. The extra local-prior
tilt misses the development threshold, and an independently parameterized
membership and identity receiver loses to the coupled sharpening arm. The
three checkpoint seeds and these sources are reused for a retrospective
analysis. [Learning traces, intervals, and Lean identities](RECEIVER_INFORMATION.md)

### Predictive Fisher on the frozen copy gate

With Adam 0.03's predictive KL budget, the full expected Fisher improves
development by **4.38 [2.94, 5.92] millibits/byte** after 16 updates.
At Adam 0.10's matched budget, the exploratory eight-update gain is
**2.31 [0.72, 4.04]**, and the designated 16- and 64-update comparisons
do not establish a gain. This is a three-seed retrospective component
study with frozen endpoints. [Direction controls, learning curves, and Lean identities](RECEIVER_FISHER_OPTIMIZER.md)

### Variable-order count cache against learned retrieval

Order-four backoff with a learned mixture improves on the sharpened
receiver by **20.49**, **30.59**, and **16.51** millibits/byte on archived
development, federal, and NASA prose. At exactly matched shortlist
access, it still gains **9.43**, **14.42**, and **10.72** millibits/byte.
All paired document intervals clear zero. Broader history helps chiefly
when it contains a target absent from the shortlist and hurts when no
old occurrence can emit it. The checkpoint backbone is frozen and the
comparisons are retrospective.
[Matched scores, receiver controls, and proofs](VARIABLE_ORDER_RETRIEVAL.md)

### Contextual address tilts inside a fixed count cache

At 64 updates, learned dot and SiLU score **−3.84 [−6.93, −1.52]**
and **−1.07 [−3.68, 0.85]** millibits/byte against the frozen count
cache on archived development. Matched SiLU beats dot by **2.77
[1.60, 4.00]**, and neither reaches the count-advancement criterion.
Saved checkpoints show modest early gains that fade while fitting
loss continues to improve. Three seeds and 128 development hosts,
with the new chronological role still sealed.
[Marginalized address learning, interventions and Lean identities](CONTEXTUAL_ADDRESS_OVER_COUNTS.md)

### Within-class contextual retrieval

A target-aware oracle with the trained logit bound has **11.38
millibits/byte** of room on 32 fit-side selection hosts when it can
redistribute mass among older positions with equal positive lexical
evidence. Actual gated changes on 128 archived development hosts are
**−0.008 [−0.039, 0.023]** for dot and **+0.0003 [0.0000, 0.0006]**
for SiLU. The latter uses zero correction in two seeds. Neither
reaches the advancement rule. The later chronological panel remains
sealed. [Headroom, matched fits, and Lean bounds](CLASS_CONSERVING_RETRIEVAL.md)

### Frozen geometry on exactly tied lexical candidates

On 1,794 target-present classes in 128 archived development hosts,
the convex geometry probe gains **14.44 [8.20, 20.93] millinats/class**
versus age and **14.15 [7.09, 21.45]** versus a trained
count-preserving shuffle. Exact choice improves from **17.73% to
20.10%** versus age. Native gains remain below the advancement
rule with both the original loss and the responsibility-weighted
loss. The fresh chronology remains sealed.
[Conditional, native and matched intervention results](CONDITIONAL_ADDRESS_GEOMETRY.md)

### Native address supervision during continued pretraining

Across three seeds and 256 matched updates on 524,288 training bytes
per arm, supervised dot and SiLU improve their corresponding
conditional reads over the equal-compute rotated-label sham by
**1.43 [1.12, 1.75]** and **0.99 [0.79, 1.19] millinats per class**.
Native all-byte effects versus native-only are **−0.40 [−0.69,
−0.11]** and **−0.66 [−0.97, −0.34] millibits/byte**. Ordinary
perplexity is **28.3150** for native-only, **28.3317** for dot,
and **28.3424** for SiLU. This is archived development on a small
warm checkpoint with three paired seeds. The fresh federal tape
remains sealed. [Matched exposure and training curves](NATIVE_ADDRESS_CONTINUATION.md)

### Continued pretraining through the integrated memory read

After 1,024 matched updates and 2,097,152 training bytes per cell,
dot and SiLU gain **+0.326 [−0.048, 0.687]** and **−0.343
[−0.749, 0.039]** millibits/byte versus the fixed count training
arm. Both trail shuffled-context training. At fixed own-decoder
weights their direct reads gain **+0.009 [0.002, 0.016]** and
**+0.066 [0.018, 0.113]**. No arm passes the fresh advancement
rule. [Native likelihood and same-decoder decomposition](INTEGRATED_ADDRESS_TRAINING.md)

### Controlled cue state with matched lexical counts

On held edited quartets with longer role gaps and longer retention
delays, the signed scan gets **85.94%** both-selector accuracy
versus **80.86%** for the additive scan and **79.43%** for matched
dot attention. The signed effect ties in one seed and does not
pass the strict superiority criterion. In an exploratory control,
changing only the default GRU's initial update-gate bias moves it
from **0.00% to 89.71%**. The paired state-swap and distractor sham
support cue transport in the controlled interface with a supplied
record map. Native source outcomes remain sealed.
[Matched state fits, interventions, and Lean recurrence identities](DEDICATED_CUE_STATE.md)

### Native next-token learning with a dedicated recurrent address

On 128 archived development hosts, count, retention GRU, additive
scan and signed scan reach perplexities **22.2431**, **22.2291**,
**22.2138**, and **22.2369**. The additive scan improves over trained
count by **0.892 [0.481, 1.300] millibits per byte**. The GRU has
the largest direct gain against the count read on its own decoder,
**0.665 [0.384, 0.944]**. Signed trails additive on the complete
predictor. No arm reaches the four-contrast threshold for opening
the fresh sources. [Matched exposure, interventions and Lean proof](NATIVE_RECURRENT_ADDRESS.md)

With the decoder and lexical classes frozen, the three reads recover
**3.2–6.4%** of the improvement allowed by the current score bound
under a target-aware oracle. The GRU gains **0.665 [0.388, 0.952]**
millibits per byte versus its own count read, against a ceiling of
**10.341 [9.356, 11.369]**. This replay uses the same opened hosts.
[Probability attribution and occurrence-swap control](RECURRENT_READ_LEVERAGE.md)

### Predictive curvature for a frozen retrieval read

A single matched-KL update on frozen GRU features gives predictive
Fisher **−0.017 [−0.074, 0.029] millibits per byte** versus Adam at
the 10 µnat calibration budget on 40 archival evaluation hosts.
The dot comparison at the only complete matched budget is
**−0.019 [−0.040, 0.004]**. Neither advances. The predictive Fisher
trace retains 63–69% of the route Fisher trace on these heads.
[Matched update study, spectra and Lean proof](PREDICTIVE_READ_CURVATURE.md)

### Same-token occurrence continuation

Counting the older successors improves the frozen GRU decoder by
**0.697 [0.475, 0.943] millinats per continuation** across 62,570
archival targets. On 488 ambiguous cases the learned GRU read beats
the swapped read by **9.217 [1.634, 17.343]** but its incremental
gain over counts is **3.952 [−0.291, 8.315]**. No learned arm
advances. [Occurrence intervention, controls and Lean proof](OCCURRENCE_CONTINUATION.md)

### Count continuation on independent text

Against the stronger frozen count baseline, the continuation read
gains **1.117 [0.627, 1.486] millinats per target** on 25 BIS speeches
and **0.115 [−0.071, 0.313]** on 32 Gutenberg essay volumes. Neither
source demonstrates a gain over the same-support probability remap.
The two-source decision misses. Prediction scoring uses 512 prefix
bytes; matched-target coverage more than doubles at about 1,024.
[Source qualification, paired metrics, and Lean proof](COUNT_CONTINUATION_TRANSFER.md)

### Visible sufficiency gate during frozen continuation scoring

The full archived gate gains **0.155 [0.030, 0.272] millinats per
target** over permuted doses and **0.124 [0.009, 0.216]** over a
constant matched to its mean calibration dose. The effects over
the tuned constant and the base-support-only gate remain uncertain.
No learned gate advances to a fresh source.
[Matched doses, support-versus-gain diagnostic, and Lean](CONTINUATION_SUFFICIENCY_GATE.md)

### Longer external counts with the decoder held fixed

With the decoder on its original short prefix, extending only the
count history lowers perplexity **25.9958 → 23.5278** on BIS speeches
and **26.2095 → 25.0836** on Gutenberg essays. Gains are **99.75
[69.48, 129.43]** and **43.91 [34.63, 54.90]** millinats per target
on the reused evaluation tapes. The two-token candidate union has
a smaller mixed effect and misses the independent-testing gate.
[Matched replay, factorial attribution and Lean proof](LONG_EXTERNAL_MEMORY.md)

### Authentic long external counts on fresh sources

With the local decoder input fixed, perplexity on Statistics Canada
is **18.46** with short external history, **18.38** with an equally
long donor and **15.54** with authentic older text. NASA Science
gives **26.95**, **26.99**, and **24.15**, respectively. Both sources
meet the registered criterion over short and donor controls. The
effect survives using the same short-history gate on both long
conditions. [Independent matched-history results and Lean](AUTHENTIC_LONG_MEMORY.md)

## Identity-start learned long-memory readers

On **68,241 next-token targets from 112 archived development hosts**, perplexity is **20.2726** for trained counts, **20.2691** for dot and **20.2625** for SiLU. SiLU gains **+0.497 [+0.212, +0.792] millinats per target** over trained counts and **+0.760 [+0.458, +1.071]** over its trained rotation. Both readers miss the registered advancement rule. [Matched controls, curves and Lean proof](LEARNED_LONG_MEMORY.md)

Under the same candidate support, decoder, gate and bounded tilt, a target-aware oracle gains **30.944 [28.971, 33.017] millinats per target** over counts on the same archived split. The learned readers recover about **2%** of their own same-decoder oracle gains. [Ceiling derivation and replay](LEARNED_LONG_MEMORY.md#how-much-could-the-bounded-reader-improve)

## Visible causal cues over frozen longer counts

On **68,241 next-token targets from 112 archived development hosts**, a six-coefficient visible-cue read improves the same decoder from perplexity **20.2726 to 20.1591**. It gains **+5.615 [+5.056, +6.196] millinats per target** over counts, **+4.006 [+3.601, +4.435]** over count temperature and **+5.476 [+4.902, +6.090]** over rotated cues. The gain is concentrated on tied candidates. The archived test passes all three registered controls. [Matched scores, geometry and Lean proofs](CAUSAL_MEMORY_CUES.md)

## Predictive-Fisher basis for Adam on the fixed cue reader

On the same **68,241 archived targets**, the Fisher basis gains **+0.182 [+0.108, +0.260] millinats per target** versus native Adam at update 128, and **+0.190 [+0.106, +0.278]** after widening the learning-rate grid. Both gains are below the prespecified +0.500 margin. The fixed-KL family misses its matching gate. [Identical-objective basis controls and trajectories](ADAM_RETRIEVAL_BASIS.md)

## Frozen causal-cue transfer on independent text

With the same decoder and coefficients, perplexity drops from **22.7719 to 22.5862** on **42,939 Python Enhancement Proposal tokens**, and from **19.8539 to 19.7571** on **58,331 House of Commons tokens**. Gains over counts are **+8.189 [7.318, 9.033]** and **+4.888 [4.443, 5.368]** millinats per target. The reader clears both other controls on both sources. Tied candidates supply the net gain. [Independent source scores and paired controls](FRESH_CAUSAL_CUE_TRANSFER.md)

## Causal allocation and matched warm continuation

Replaying class-mass changes alone recovers **7.588 of 8.189** millinats per target on reopened Python proposals and **4.515 of 4.888** on reopened Commons debates. Within-class changes recover **0.628** and **0.397** respectively. During matched warm continuation, fixed global cues gain **+6.195 [5.571, 6.836]** over trained counts at **68,241** archived targets. The learned tie-only reader does not pass all registered controls. [Allocation intervention, ordinary training and Lean proofs](CUE_ALLOCATION_AND_CONTINUATION.md)

## Evidence class allocation in training from random decoder weights

On **170,333 development targets from 256 hosts**, the class-only read with transferred cue weights reaches **31.9545 perplexity** versus **32.0834** for separately trained longer counts. It gains **+4.025 [2.777, 5.286] millinats per target** over trained counts and passes the complete registered gate. The full transferred read reaches **31.6768** on average and misses the all-seed criterion. The newly trained metadata head loses to its trained rotation. [Cold-start learning, all arms, and audit](COLD_CLASS_ALLOCATION.md)

## Independent cold decoder transfer

Transferred class-only allocation with the cold-trained decoder lowers perplexity **24.3860 → 24.2906** on **55,911 RFC targets** and **32.9195 → 32.7872** on **93,720 astrophysics targets**. It gains **+3.917 [1.887, 5.929]** and **+4.026 [2.785, 5.245]** millinats per target over trained counts and clears each same-checkpoint replay control on both sources. [Source transfer, audit, and decoder-credit analysis](COLD_CLASS_TRANSFER.md)

## Targeted decoder credit during ordinary memory training

With the same class reader, training data and initialization, a targeted decoder-credit floor reduces active perplexity **31.9545 → 29.3449** and decoder-only perplexity **43.9377 → 39.0312** on **170,333 development tokens across 256 hosts**. The floor passes all learning and assignment comparisons against ordinary, uniform and reverse controls. The standalone decoder still trails local-only training. [Matched results, learning curves, and Lean statements](DECODER_CREDIT_TRAINING.md)

## Decoder credit on fresh court opinions

On **85,522 targets in 55 opinions across 34 dates**, the targeted floor lowers active perplexity **33.8254 → 31.6713** and decoder-only perplexity **57.8140 → 52.0785** versus ordinary memory training. Active gains over equivalent uniform and reversed credit are **+32.926 [30.914, 35.004]** and **+34.032 [32.047, 36.102]** millinats per target. The court panel passes all comparisons. Both candidate economics panels missed source qualification, leaving one independent publisher. [Frozen scores, controls, and qualification audit](DECODER_CREDIT_TRANSFER.md)

## Decoder credit after a matched 4,096-update continuation

Starting from the ordinary cold checkpoint, switching to targeted credit improves active loss by **+4.650 [4.055, 5.293]** and decoder-only loss by **+15.943 [14.914, 17.055]** millinats per target across **256 archived development hosts and 170,333 targets**. From the floor-trained cold checkpoint, continuing the floor gains **+3.181 [2.673, 3.714]** active and **+12.521 [11.675, 13.426]** decoder-only. The matched start restores the exact optimizer state. A separate probability swap attributes almost all of the earlier cold gain to the native decoder. [Learning trajectories and full-vocabulary diagnostic](DECODER_CREDIT_WARM.md)

The warm benefit survives a one-pass fit over new documents on both web panels. On **39,581 targets in 34 independent Census articles**, one-pass targeted credit improves decoder-only loss by **+9.531 [8.293, 10.969]** and **+6.855 [5.790, 8.178]** millinats from the two starting histories, while active gains of **−0.795 [−1.772, 0.327]** and **−1.369 [−2.222, −0.411]** miss the active noninferiority rule. [Web and independent-source metrics](DECODER_CREDIT_WARM_EXPANDED.json)

## Single-step checks of AdamW decoder-credit corrections

On **5,562 targets across 24 held trial families**, the active check gains **+10.56 [−20.59, 44.48]** and **+3.41 [−17.81, 22.68]** micro-nats per token over a matched constant reduction from the ordinary and floor histories. A KL cap similarly shows no clear gain over its matching constant scale. Neither history passes the registered criterion. In a separate numerical audit, the exact and detached active gradients agree on 47 of 48 tested finite-change signs, and an exact-gradient constraint helps calibration without a clear held gain. [Matched controls, trajectories and formal scope](DECODER_CREDIT_UPDATE_PILOT.md)

## Calibrating support membership without changing conditional predictions

The web-fitted membership calibration improves the targeted credit contrast on held web by **+1.192 [0.774, 1.618]** and **+1.118 [0.723, 1.523]** millinats per target, for the ordinary and floor starting histories. On **21,946 targets in 21 independent NIST articles**, the same frozen offsets improve the contrast by **+1.264 [0.862, 1.700]** and **+1.164 [0.789, 1.571]**, clearing the transfer rule for both. Continuous rescaling of copy memory slightly weakens both independent contrasts. [Membership and conditional losses, matched controls, and Lean proofs](OUTPUT_SUPPORT_CALIBRATION.md)

## Contextual support head on independent NOAA articles

On **72,518 next-token targets from 56 NOAA Fisheries articles across 43 dates**, the head improves over a fitted constant by **+17.117 [14.648, 19.722]** and **+16.500 [14.118, 19.013]** millinats per target from the two starting histories. It also clears the matched rotation and continuous copy-scaling references. A three-feature model of copy entropy, support size and longest suffix recovers more than **98%** of the two point gains. At equal measured first-step KL the exact Fisher direction beats Adam on tuning loss in all 12 cells. The converged heads differ by only **0.184 millinats** on NOAA. [Matched results, interpretation and Lean proof](CONTEXTUAL_SUPPORT.md)

### Finite predictive step on a frozen support head

At 0.100 millinats of fit KL per eligible token, an exact solve adds 0.000013–0.000017 millinats of fit loss reduction over the damped full Fisher direction. The three checkpoints share the same 3,823 fit targets and 1,959 reused development targets. This is a one-step numerical diagnostic. [Derivation, Lean verification and geometry](FINITE_PREDICTIVE_BUDGET.md)

### Joint training of the contextual copy-support head

On 38,767 independent NSF targets over 29 dates, joint Adam lowers perplexity from 31.1925 to 30.6798, versus 30.7578 for the frozen head on the ordinary decoder. The paired gain over frozen replay is 2.541 [1.800, 3.355] millinats per target and passes all registered controls. Head-neutralized and memory-bypassed predictions trail the ordinary decoder. Fisher gains 0.259 [0.121, 0.400] over Adam and misses the advancement margin. [Matched trajectories and dataset receipts](JOINT_SUPPORT_TRAINING.md)

## Two-view Fisher at matched predictive movement

Across three archived checkpoints and 3,822 targets from 32 development hosts per checkpoint, two-view Fisher reduces memory-off KL by 29–39% relative to active-only Fisher at matched fitting active KL. Active log-loss gains improve by 0.189–0.358 millinats per target relative to that control. Memory-off gains are 0.007–0.098 millinats smaller in all three seeds. The one-step commissioning gate fails. [Full paired controls and geometry](TWO_VIEW_FISHER_REPLAY.md)

## Native class-mass crossover on opened web text

On **64,960 independent Dallas Fed targets**, the host-block constrained geometry head lowers native perplexity from **41.7416 to 39.7747**, a gain of **48.268 [42.660, 54.359]** millinats per target. It beats constrained affine and shuffled controls. Copy-hit gain is **69.908 [61.344, 78.927]** and copy-miss gain is **−6.674 [−12.136, −1.409]** over the frozen decoder. The prespecified subgroup guard fails. [Held calibration comparison](NATIVE_LABEL_CALIBRATION.md#independent-dallas-transfer)

On **38,657 Cleveland Fed targets**, the unchanged policy lowers perplexity from **37.964 to 35.367** and loses **11.465 [6.449, 16.648]** millinats per copy miss. On **39,221 CERN targets**, perplexity falls from **40.270 to 38.646** and copy-miss gain is **+2.156 [−4.275, +8.028]**. Both fail the copy-miss noninferiority criterion. [Independent replication](NATIVE_LABEL_CALIBRATION.md#cleveland-fed-and-cern-replication)

Frozen native odds and entropy cells attribute **13.526 [7.175, 19.653]**
of the **13.621 [5.422, 21.400]** millinat CERN–Cleveland copy-miss
difference to context mix. The within-cell term is **0.094 [−3.445, 3.755]**.
[Retrospective attribution](NATIVE_LABEL_CALIBRATION.md#why-cern-and-cleveland-differ-on-misses)

On **53,999 opened development targets from 64 hosts**, the learned
mass-conserving receiver lowers native perplexity from **35.671 to
27.827** and preserves every copy-miss probability. It gains **23.276
[21.496, 25.033]** millinats over the conserving constant and **16.226
[14.813, 17.631]** over the conserving shuffled head. Stock copy remains
better on overall likelihood while raising miss loss by **190.372**
millinats per target. [Frozen receiver comparison](MASS_CONSERVING_READER.md)

On **68,510 independent APNIC targets across 44 dates**, the same frozen
receiver lowers perplexity from **40.209 to 29.759**. It gains **19.378
[17.508, 21.209]** millinats over the conserving constant and **13.031
[11.506, 14.555]** over the conserving shuffled head. Copy-miss probabilities
remain identical. [Source-disjoint transfer](MASS_CONSERVING_READER.md#independent-apnic-transfer)

On a 64-host evaluation role from opened web development text, constrained label calibration gains **28.625 [22.374, 35.309]** millinats per target over the frozen conditional decoder. The copy-miss lower bound misses the registered protection floor. In a separate matched metadata/dot comparison on 53,999 targets per seed, crossing metadata entropy into the dot native decoder adds **1.385 [1.048, 1.719]** millinats per target over using dot entropy. [Frozen calibration and matched geometry diagnostic](NATIVE_LABEL_CALIBRATION.md)

On the separate opened 256-host development panel, mixing 75% of the frozen ordinary class mass with 25% of the conditional-retention mass improves native log loss by **2.835 [2.435, 3.229]** for copy hits and **2.368 [1.864, 2.875]** for copy misses over ordinary. Full restoration misses the hit gate. The intervention combines two frozen decoders. [Crossover controls and trade-off curve](NATIVE_MASS_CROSSOVER.md)

A trained native class-mass KL arm reduces teacher divergence and worsens native copy-miss loss by **1.192 [1.030, 1.350]** millinats per target over conditional retention. Adding full native KL instead improves mean copy-miss loss by **1.351 [1.170, 1.530]**, with one of three seed effects negative. The prespecified copy-miss transfer gate misses. [Matched 18-cell training audit](NATIVE_MASS_CROSSOVER.md#does-one-decoder-learn-the-correction)

## Conditional retention on independent Richmond Fed prose

Across 35,666 targets from 26 publication dates and three matched training seeds, conditional KL improves over ordinary training by **2.060 [1.484, 2.636]** millinats per target with memory on and **5.677 [4.571, 6.839]** with memory off. Perplexity moves from **26.5499 to 26.4952** and **38.7645 to 38.5451** respectively. The held gate passes. The standalone gain is concentrated on targets present in copy support. The standalone decoder loses **3.641** millinats per target on copy misses while the combined prediction improves by **2.297**. Full KL also improves both aggregate modes and membership-only KL worsens memory-on loss. [Matched controls, learning curves and Lean derivation](CONDITIONAL_RETENTION.md)

## Uniform native credit on independent EIA prose

On **34,410 targets across 40 publication dates**, the frozen uniform-credit continuation gains **4.941 [4.264, 5.612]** millinats per target with memory bypassed. With memory active it loses **2.300 [1.828, 2.775]** millinats per target, outside the 0.500 noninferiority margin in all three seeds. Memory-assisted perplexity is **22.318 ordinary and 22.369 uniform**. Independent CPU and HiPerGator GPU replays returned the same decisions and agree to the reported precision. [Held transfer, matched controls and strata](NATIVE_CREDIT_TRAINING.md#independent-eia-result)

## Six-coefficient metadata, dot and SiLU readers

On **220,621 archived development targets per seed**, metadata improves memory-on loss over fixed-projection dot by **4.617 [4.347, 4.897]** millinats per target with the ordinary objective and **4.580 [4.316, 4.852]** with uniform credit. SiLU differs from dot by about 0.001 millinats under both policies. Ordinary active perplexity is **27.5223 metadata, 27.6496 dot and 27.6497 SiLU**. This comparison matches the fitted address head size and training exposure. [Controls, activation geometry and paired results](MATCHED_ADDRESS_FEATURES.md)

## Scaled SiLU with a frozen decoder

The fit-selected 10× SiLU scale changes the weighted local copy-allocation directions by **9.9–10.4%** relative to dot. The matched three-seed, 512-update reader comparison on **220,621 archived targets per seed** scores active perplexity **28.33375 dot**, **28.33377 unscaled SiLU** and **28.33395 scaled SiLU**. Scaled SiLU misses the advancement gate against both controls. [Allocator derivation and paired results](COPY_ALLOCATOR_TANGENT.md#matched-512-update-prediction-test)

### Training with the conserving reader

| Opened FineWeb-Edu diagnostic | Paired result | Advancement |
| --- | --- | --- |
| One-step copy-miss sensitivity | Correct sign on 12/12 checkpoint probes. Quarter-step errors of 0.001–0.005 millinats versus 0.659–0.756 for a matched sign-randomized predictor. | Mechanism criterion passed in all three seeds. |
| Guard projection, 32 steps | Reduces native miss cost by 4.9–7.4 millinats against conserving training, leaving 80.8–88.4 millinats above native-only. | Miss cost exceeds the 10-millinat limit. |
| Separated gradients, 128 steps | Exact native parameter and optimizer-state parity. Gain over a frozen head of 0.475, 0.554 and 0.494 millinats. | One of three seeds meets the 0.5-millinat gate. |

The monitor has 1,972 targets including 599 copy misses per seed. The 128-step arms see 124,154 matched training targets per seed. [Report and paired decisions](DECODER_GRADIENT_GEOMETRY.md)

### Candidate-level conserving scores

| Panel | Targets per seed | Frozen receiver PPL | Affine PPL | Nonlinear PPL | Nonlinear with rotated training PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opened FineWeb-Edu evaluation | 53,999 | 27.827 | 27.196 | 27.108 | 27.110 |
| Opened APNIC, same selected heads | 68,510 | 29.759 | 28.770 | 28.697 | 28.699 |

The nonlinear head beats matched affine on both panels and fails the registered alignment comparison against the rotated training control. The frozen receiver's copy-miss probabilities are unchanged by all candidate edits. [Matched results and feature attribution](CANDIDATE_GEOMETRY.md)

The frozen metadata head transfers to 36,896 independent DataCite targets per seed. Perplexity is 48.130 native, 29.714 frozen conserving, 28.435 metadata affine, and 28.428 metadata nonlinear. The nonlinear gain is 44.238 [36.115, 54.227] millinats over frozen and 0.221 [−1.719, 1.879] over matched affine. All 10,552 copy misses per seed retain the exact native probabilities. The nonlinear advancement rule fails. [Independent source comparison](CANDIDATE_GEOMETRY.md#independent-datacite-transfer)

### Same-token WikiSQL occurrence probes

| Opened monitor test | Result |
| --- | --- |
| Flash, float32 swap correction | +0.0178 [0.0033, 0.0347] logits of absolute movement above matched background. Strict both-order factual and changed quartets remain 37/48. |
| Protected, float32 swap correction | +0.0226 [0.0092, 0.0391] logits of absolute movement above matched background. Strict quartets rise from 34/48 to 35/48. |
| Evidence-occurrence ranking | Real question 68.1%, metadata 70.1%, wrong question 71.5%. |

Both swap policies miss the 0.05-logit gate and the contextual ranking probe misses the two matched controls. All 16 monitor families are present. [Matched intervention and Lean proof](WIKISQL_OCCURRENCE_GEOMETRY.md)

### Fixed-route omitted values

| Opened evaluation | Result |
| --- | --- |
| WikiSQL, omitted write in blocks 9–16 | Weakest margin rises +0.310 logits and strict quartets go from 34/48 to 37/48. Excluding the evidence term leaves +0.078 logits. |
| WikiSQL, original evidence dose | Evidence beats other omitted values by +0.132 [0.031, 0.265] logits and a norm-matched directional sham by +0.192 [0.022, 0.445]. The advancement rule passes. |
| PG19, 16 books and 2,048 tokens per seed | Perplexity is 13.668 protected, 13.182 after restoring all omitted values in blocks 9–16, and 12.261 full Flash. The matched four-token cue misses its gate. |

The WikiSQL evidence blocks are supplied from annotations. The result establishes causal value restoration in the frozen reader. [Derivation, paired interventions and language loss](OMITTED_EVIDENCE_VALUES.md)

On 32 linked 2Wiki families with both option orders, native Flash has 123/192 individual presentations correct versus 118/192 for protected, but strict paired correctness falls from 39/96 to 31/96. The annotated bridge-value intervention returns 39/96 and misses both matched controls. [2Wiki transfer and order decomposition](OMITTED_EVIDENCE_VALUES.md#separate-2wiki-bridge-evidence-test)

### Order and isolated candidate reads

| Opened evaluation | Frozen protected | Paired SiLU | Tied isolated Flash | Two-pass exchange |
| --- | ---: | ---: | ---: | ---: |
| 2Wiki strict both orders, 48 families × 3 readers | 54/144 | 53/144 | 92/144 | 83/144 |
| WikiSQL strict factual and changed under both orders, 48 families × 3 readers | 86/144 | 76/144 | 119/144 | 100/144 |

Isolated Flash exceeds the frozen reader on both datasets. The 2Wiki candidate-only contrast is inconclusive and the WikiSQL sham motion exceeds the limit. The PG19 two-token cue lowers perplexity to 13.642 from 13.668 across 2,048 targets per reader on 16 books, with a matched-background interval spanning zero. [Methods, controls, and Lean audit](PAIRED_ORDER_LEARNING.md)

On factual WikiSQL worlds, isolated Flash scores 131/144 intact, 93/144 after answer-cell masking, and 127/144 after equal-length unrelated-cell masking. The signed margin contrast is +1.927 [1.491, 2.382] logits. [Controlled evidence masking](PAIRED_ORDER_LEARNING.md#which-cells-does-the-isolated-reader-depend-on)

### SQUALL held table transfer

On 91 source-disjoint pages and three checkpoints, tied scoring changes genuine both-order fact-swap accuracy from 237/273 to 248/273 under protected attention and 255/273 to 264/273 under Flash. Neither satisfies the five-point accuracy and sham criteria. In a fixed 24-article trace, genuine-minus-sham movement along the final answer-score direction is +5.918 [4.666, 7.119] logits under protected and +6.342 [5.306, 7.377] under Flash. [Matched transfer, layer traces and Lean bounds](SQUALL_ROW_ATTACHMENT.md)

### Causal row-state transfers and scientific-table boundary

On the opened 24-article SQUALL mechanism panel, block-24 answer-position transplants reverse the prediction toward the donor in both directions on 68/68 competent protected cases and 72/72 competent Flash cases. Donor effects exceed equal-dose rotated and unrelated-cell controls by at least 4.83 logits across the four attention-by-recipient comparisons. [Causal patching](SQUALL_ROW_ATTACHMENT.md#does-the-residual-carry-the-answer)

On 41 QASPER-disjoint SciTabAlign papers, balanced accuracy is 50% with and without the full table in both attention modes. The equal-dose rationale-versus-sham margin contrasts are near zero with paired intervals spanning zero. [Scientific source and competence result](SCITAB_EVIDENCE_MASK.md)

### Held causal subspace transfer

On 32 SQUALL articles unused for patch fitting, across three frozen paired endpoints, a block-16 rank-four donor projection recovers 95.6–96.2% of the mean full-state transfer across both modes and orientations. It uses 53–56% of squared donor norm, and one fitted direction recovers 97.1–98.2% descriptively. A same-dose permutation moves the score by 0.21–0.28 logits, versus 4.53–4.88 for rank four. The donor comes from the alternate input. This is a causal representation result. [Intervals, controls and proof](SQUALL_SUBSPACE_TRANSFER.md)

### Linked next-token loss on SciGen development

On 48 native-description papers with 119 exact linked tokens per seed, masking the value-bearing cell raises next-token loss over an equal-dose sham by 2.270 [1.898, 2.664] nats/token under protected and 2.360 [2.001, 2.742] under Flash. Paired effects on other description tokens are near zero. Both frozen modes pass. The authored test remains sealed. [Source audit, next-token comparison and controls](SCIGEN_LINKED_CONTINUATION.md)

### Fact-edit geometry across decoder blocks

On 32 SQUALL intervention articles separate from the 24 used to fit the axes, genuine-minus-sham cosine is 0.674 [0.550, 0.784] under protected attention and 0.725 [0.632, 0.812] under Flash at block 16. At block 8 both intervals span zero. The independently fitted block-16 axes agree across modes at cosine 0.9986–0.9988. [Layer profile, control and figure](SQUALL_LAYER_GEOMETRY.md)

### Outcome-aware SciGen dose control

On 48 opened development papers, choosing a dose from the realized linked-token outcomes gives the SQUALL axis only 0.006 nats/token beyond an equal-norm permutation in both modes, with both paired intervals spanning zero. [Finite-grid comparison and constant-dose control](SCIGEN_LINKED_CONTINUATION.md#how-much-could-a-single-direction-help)

### Donor-free next-token receiver on authored SciGen

On 74 fresh expert articles with 204 linked tokens per seed, the SQUALL direction receiver improves linked NLL over frozen by −0.0009 [−0.0151, 0.0078] nats/token with protected attention and 0.0042 [0.0006, 0.0082] with Flash. Both same-dose permutation comparisons are unresolved and both modes miss the 0.05 advancement floor. The native non-linked and PG19 loss guards pass. [Sealed comparison and controls](SCIGEN_LINKED_CONTINUATION.md#can-one-input-predict-the-right-dose)

### Site-local intervention on SciGen development

On 48 development papers and three paired endpoints, a current-state predictor reduces linked NLL by −0.043 [−0.119, 0.024] nats/token protected and −0.040 [−0.118, 0.030] Flash relative to zero dose. Both modes miss the prespecified gain over matched prefix and shuffled-axis controls. About 28–29% of linked positions do not benefit from either fixed-dose sign. [Full comparison and decomposition](SCIGEN_POSITION_DOSE.md)

### Evidence use in native SportSett development recaps

On 48 matched 2017 validation games, covering the linked points cell rather than an equal-token sham raises linked NLL by 3.318 [2.999, 3.660] nats/token protected and 3.295 [2.979, 3.630] Flash. The other-token contrast is below 0.008 nats/token in magnitude. Both frozen readers pass. This is evidence use in the opened recaps. The 2018 season stays sealed for a later predictive test. [Scorecard, admission and trigger audit](SPORTSETT_EVIDENCE.md)

### Forecasting when a SportSett points lookup applies

A binary predictor fitted on 600 earlier-season games improves 2017 trigger eligibility log loss from 0.659 for phrase alone to 0.559 after adding visible table features. The game-paired improvement is 0.100 [0.071, 0.129]. This measures eligibility forecasting rather than a change to the language model. [Forecast metrics and role hashes](SPORTSETT_EVIDENCE.md#is-the-lookup-opportunity-visible-in-the-prefix)

### Earlier-season calibration of gated SportSett copy

All 18 fits select an exact zero copy dose across constant, phrase, and phrase-plus-table gates, three frozen endpoints, and both attention modes. Opened 2017 next-token gains are therefore exactly zero over 445 triggers. The fixed global mixture does not advance. [Paired design, outcomes and boundaries](SPORTSETT_EVIDENCE.md#fixed-copy-weights-select-zero)

### SportSett native-aware copy calibration

On all 445 opened 2017 trigger windows, earlier-season table-plus-native calibration improves game-averaged NLL by 0.0223 [0.0132, 0.0334] nats/window protected and 0.0092 [0.0043, 0.0139] Flash over frozen. Native-only and shuffled-feature controls stay at zero. Full-recap gains are 0.000051 and 0.000017 nats/token. The 2018 season is still sealed. [Native-odds comparison and miss guard](SPORTSETT_EVIDENCE.md#a-copy-policy-adjusted-for-the-models-native-odds)

### SportSett probability-preserving copy

On the same opened 445 windows, the table-restricted rule gains 0.0174 [0.0084, 0.0291] nats/window with protected attention and 0.0032 [0.0017, 0.0050] with Flash. Both miss the matched-control gate. Exactly 132 observed strings outside support are preserved. A wrong-player substitution within support adds 0.6841 and 0.2889 nats/window respectively. The 2018 test stays sealed. [Support comparison and controlled lookup errors](SPORTSETT_EVIDENCE.md#preserving-the-probability-of-all-other-strings)

### SportSett current-versus-previous temporal preference

On 48 opened games paired across three endpoints, the native current-number preference is 5.50–5.73 nats in log odds. Swapping current and stale points in the target row rather than a matched sham row reduces that preference by 8.47–9.41 nats in both attention modes and both column orders. Target swaps reverse the preferred number in 143/144 or 144/144 endpoint-by-game instances per stratum. [Temporal comparison and cluster-paired intervals](SPORTSETT_TEMPORAL_EVIDENCE.md)

### Evidence under reversed time labels

For 14 payroll releases spanning 28 distinct observation months, both frozen readers pass the earlier and revised query tests in both column orders. The target swap lowers original-answer log odds by 3.946–6.949 nats more than an unrelated matched edit. The controlled prompts omit the disclosed arithmetic change and validate all 112 edited strings. The superseded run had four signed-string mismatches. [All eight contrasts](BALANCED_CHANNEL.md#payroll-revisions)

On 48 opened SportSett games in 41 all-source groups, the original-versus-target-swap input transmits 0.816–0.866 bits to a two-candidate sampled answer, compared with 0.018–0.030 for an unrelated swap. On 24 games held out of direction fitting, the block-24 number-pair projection recovers 38.2–44.1% of the full mean shift. The matched controls separate clearly, but recovery misses the 50% rule. [Information and intervention results](BALANCED_CHANNEL.md#a-second-question-on-basketball-recaps)

### Memory learning at matched predictive KL

On 53,999 opened FineWeb-Edu targets across 64 hosts, after 124,154 update targets in each of three seeds, perplexity is 27.007 for Adam 0.03, 26.966 for full Fisher, 26.968 for diagonal Fisher and 26.962 for a static affine reference. The full step gains 1.505 [0.635, 2.462] millinats per token over matched Adam. The gain over diagonal is 0.065 [−0.110, 0.256]. The overall optimizer criterion fails. In a separate coordinate intervention full Fisher beats the average loss of eight rotated diagonal fits by 1.013 [0.332, 1.734] millinats per token, passing that narrower rule. The decoder follows a common trajectory. [Training, cost decomposition and coordinate controls](ONLINE_FISHER.md)

### Frozen receiver transfer at step 128

On previously opened publishers disjoint from training, full Fisher rescoring with fixed support mass reduces stock-copy perplexity from 29.072 to 28.496 on APNIC (68,510 targets, 44 dates) and from 28.434 to 28.037 on DataCite (36,896 targets, 31 dates). Diagonal Fisher reaches 28.499 and 28.046. All 30,974 misses per seed preserve the native prediction exactly in each constrained arm. The joint optimizer transfer rule fails on three of four comparisons. [Held scores by date, seed and support membership](ONLINE_FISHER.md#does-the-result-transfer-to-other-publishers)

### How much does an intermediate answer direction control?

On 24 opened SportSett games in 20 all-source components, preserving only the regenerated projection at block 28 retained **37.7–38.0%** of the downstream effect of the perpendicular block-24 patch. Removing it cost 38.2–39.8%. Both miss the 50% criterion across protected and Flash attention and two column orders. Block 30 gave a descriptive 61.4–63.8% when keeping the projection. [Interventions and proof](RESIDUAL_TRANSPORT.md) · [Explore the layers](https://www.raulv.dev/KAM/receiver-rewrite.html)

### Crossing memory membership with conditional probabilities

| Perplexity, lower is better | Stock | Preserve native mass and rescore | Stock mass and learned conditional | Targets per seed |
| --- | ---: | ---: | ---: | ---: |
| APNIC | 29.072 | 28.496 | **27.472** | 68,510 |
| DataCite | 28.434 | 28.037 | **26.642** | 36,896 |

Both publishers had already been scored. Of the three components tested, only within-memory rescoring passed the dominance rule on both. The combined reader retains stock miss probabilities. [All eight combinations, intervals and proof](SUPPORT_SPLIT.md)

### Training on observed hits instead of predicted membership

On 53,999 FineWeb-Edu targets in 64 opened hosts, the observed Hessian improves over the predictive Fisher by **0.002 [−0.018, 0.021] millinats per token** at step 128 and over eight shuffled controls by **0.005 [−0.004, 0.013]**. Both miss the requirement of at least 0.5 in every seed with positive lower intervals. [Learning curves and two publisher checks](HIT_CURVATURE.md)

### SRON independent transfer with a fixed combined reader

The combined reader passed both prespecified parent comparisons in all three seeds on **23,772 targets from 23 articles on 22 dates**. Perplexity was **26.603**, versus 28.174 for stock copying and 27.509 for the original constrained reader. The paired reductions in log loss were 57.389 [51.672, 63.244] and 33.499 [29.727, 37.153] millinats per token. Replacing full Fisher with diagonal Fisher in the combined reader gave 26.606, an unresolved difference. All combined comparisons retain the stock probability of every miss. [Decision, split scores and same-mass controls](SPLIT_CONFIRM.md) · [Two-dimensional comparison](../demo/transfer-plane.png)

### Predicting whether the next token is in memory

All entries are next-token perplexities on the same targets within each row, pooling mean log loss across three seeds. Only the probability assigned to the remembered set changes. The conditional token predictions stay fixed.

| Source | Status | Targets per seed | Combined reader | Full membership predictor |
| --- | --- | ---: | ---: | ---: |
| FineWeb-Edu, 64 hosts | Development | 53,999 | 26.0589 | 25.4901 |
| APNIC | Opened | 68,510 | 27.4725 | 26.8268 |
| DataCite | Opened | 36,896 | 26.6419 | 25.7398 |
| San Francisco Fed, 63 dates | Independent publisher | 86,961 | 22.646 | **21.681** |

On the independent publisher the gain over the earlier combined reader was **43.567 [38.568, 48.801] millinats per target** with a paired date bootstrap. The equal-size calibration spline scored 22.483. The full predictor cleared the prescribed margins against all nine controls. Hits contributed +66.887 and misses −23.320 per total target. A single entropy difference on top of the smaller spline gave 21.763, retaining 89.58% of the full gain over that spline and missing the 90% rule. The signed-product substitution did not improve the fitted model on the opened publishers. [Independent evaluation](MEMBERSHIP_CONFIRM.md) · [Controlled example and opened results](odds_example/README.md)

### Training the decoder to predict membership

Six training objectives per seed used 124,154 continuation targets each. On the same 53,999 FineWeb-Edu development targets above, the decoder **without the reader** scored 35.5759 for ordinary training, 35.5732 for an auxiliary probe and 35.5721 with shuffled probe labels. The auxiliary gain over ordinary training was +0.076 [−0.034, +0.189] millinats per token. Neither primary training comparison passed. [Endpoint scores, learning curves and local geometry](NATIVE_CREDIT.md)

### Intervention and sensitivity checks on the same records

With all nine compact coefficients fixed, replacing the real entropy difference by its fit mean increased perplexity from 26.869 to 27.439 on APNIC and from 25.812 to 26.540 on DataCite. Reflection and permutation also worsened both. [Three interventions](GAP_INTERVENTION.md)

In the independent sample, the fourteen-coefficient reader improves over both the earlier reader and the equal-size spline on every whole letter under each seed. Against the earlier reader, reweighting the 126 letter-by-membership cells reaches a tie at a minimum KL cost of 0.120075 nats. [Sensitivity calculation and anonymized scores](FINITE_SHIFT.md). These checks add no new evaluation tokens.

### How much does a lower bound on memory probability cost?

On the same opened APNIC and DataCite panels, imposing the original decoder’s probability as a minimum changed perplexity from 26.82683 to 26.82695 and from 25.73981 to 25.73921. The paired log-loss gains for the free reader were +0.005 [−0.023, +0.033] and −0.024 [−0.048, +0.0004] millinats per target. Keeping only increases above the original copier retained 93.86% and 97.38% of the reader’s log-loss gain. Both restrictions use the same frozen conditionals. No competing mixture was trained. [Full results](MIXTURE_BOUNDARY.md) · [Explore the geometric constraint](https://www.raulv.dev/KAM/mixture.html)

### Projecting the entire prediction into the copy mixture family

Using each frozen forecast to construct its closest copy mixture lowered perplexity from 25.49010 to 25.43809 on the opened 53,999-token web panel, 26.82683 to 26.77886 on 68,510 APNIC targets and 25.73981 to 25.68444 on 36,896 DataCite targets. The free reader’s gains against its projection were −1.789 [−2.221, −1.372] and −2.154 [−2.762, −1.588] millinats on the publishers. Its proposed advantage failed. The projection uses the original reader as its input. These records do not evaluate an independently trained copier. [Full comparison and proof](MIXTURE_PROJECTION.md)
