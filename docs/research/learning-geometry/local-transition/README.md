# Let the sensor set the usual odds

A phone-trained model learned something useful about which reading comes next. Its usual odds can be wrong on a different sensor. On a previously unexamined phone dataset, we got better predictions by using a local transition table for the usual odds and asking the neural network how this history differs from an ordinary one.

**MotionSense perplexity fell from 8.84 to 8.45.** A local transition table alone gave 9.28. This method needs labeled calibration data from the new sensor. It worked with both ordinary dot attention and radial attention. The evidence supports a change to how predictions are combined, with no general advantage for radial attention or pretraining established here.

![Paired effects across five sources and detailed results on MotionSense](local.png)

**Follow-up with stronger counts.** A [longer count history](../motion-counts/README.md) beat the one-symbol table on every sensor panel. We then [varied the history used for centering](../motion-depth/README.md). Keeping the longer table while centering the network on just the latest symbol gave the best results on the four external panels, but the calibrated network still led on its original phone data. We froze that recipe and [tested it on a new watch dataset](../watch/README.md).

## Derive the correction

Take histories that end with the same reading c. For each candidate y, let z be the model's score on a particular history. Use separate calibration people to compute its average score μ among histories ending in c. From these same people, count how often c leads to y and add half a count to every possible outcome. Call the resulting probabilities b.

    new score(y) = log b(y | c) + β [z(y) − μ(y | c)]
    prediction   = softmax(new score)

Suppose a recent reading is usually followed by a rise 1 time in 4. Its local log odds of a rise are log(1/3). This history gives a neural log-odds score of 1.4. The network usually says 0.6 for this latest reading. At β = 0.5 we add only 0.5 × (1.4 − 0.6) = 0.4. The result is a rise probability of 33.2%. It respects the local starting point while allowing the earlier history to shift the forecast.

Why subtract μ? Consider the log odds of any two outcomes. For a fixed slope β, require their average corrected log odds on the calibration histories to equal the table's log odds. For any affine update a + β z, averaging gives a + β μ. Solving for a forces a = log odds from the table − β μ. Differences between two histories ending in c remain scaled by β. A fixed bias in the original scores for that last reading cancels. Average log odds and average probabilities are different constraints.

[Seven Lean results](Center.lean) · [Axiom audit](proof.log) · [Standalone NumPy implementation](conditional.py). The proof also identifies μ as the weighted squared-error projection onto constants for a group with normalized weights. The empirical comparison tests whether the adjustment helps a new person.

## Evidence and counterexample

After the [alternative-label experiment](../teacher-information/README.md), HAR70+ was already open. We designed this rule then, tested it on four opened sources, and fixed the rule and evaluation before obtaining [MotionSense](confirmation/README.md) recordings. The student has 64,336 parameters. It scores the two halves of a nine-symbol history separately and was trained on a full dot model's probabilities. Its neural weights stayed frozen.

| Source | Status | People | Targets per start | Original PPL | Table PPL | Corrected PPL |
|---|---|---:|---:|---:|---:|---:|
| MotionSense | Independent | 22 | 135,168 | 8.84 | 9.28 | **8.45** |
| HAR70+ | Development | 16 | 89,584 | 8.25 | 7.70 | **7.19** |
| MHEALTH | Development | 8 | 111,960 | 12.41 | 12.31 | **11.65** |
| Daily and Sports | Development | 6 | 53,760 | 9.62 | 9.89 | **9.04** |
| Original phone | Development | 6 | 8,168 | **7.38** | 9.08 | 7.79 |

On the original phone, overwriting the local odds cost 53.50 millinats per prediction compared with global calibration. The correction should not be applied unconditionally. It assumes a change in local transition rates and a reasonably stable relation between earlier context and the next outcome. The table uses target-domain supervision. This is not zero-shot transfer.

## Why this helped

On HAR70+, the model's changes in scores favored the observed outcome by 138.17 millinats per reading relative to the table expectation. Moving probability away from the table cost 68.61 in KL divergence. The difference was a saving of 69.56. On MotionSense the corresponding figures were 184.48 − 90.46 = **94.02**. The identity holds per target. For table distribution b, corrected distribution q and score edit d, the change in log probability of the actual answer y is

    d(y) − E_b[d] − KL(b ∥ q).

In a second test we matched histories by wearer, absolute prediction position and latest symbol. We randomly reassigned histories within these groups, preserving the set of predictions. On MotionSense this cost 173.23 millinats relative to using the authentic history. That is a sensitivity measure. [Pooling matched forecasts](history/README.md) asks how much the older details contribute beyond the group's average.

## Reproduction and scope

Fit β on [0,4] on the calibration participants, leaving each one out in turn, fitting counts and averages on the others, and averaging validation losses equally across people. Rebuild the averages and counts with all calibration participants after selecting the scalar. Unobserved conditioning symbols use the overall mean and uniform table. The original comparator fits a global multiplier and 16 offsets. The two simpler combinations use the same folds and independently selected weights to combine the table with either uncentered scores or probabilities. No evaluation subjects enter any fit.

The paired controls on HAR70+ were the table, original student and mismatched histories. The respective gains were 69.56, 137.49 and 123.61 millinats. Repeating on 82,888 predictions after a stricter sequence overlap filter preserved all three gains. Uncentered addition and probability mixing lost 27.80 and 68.42 to centering. See [the independent test](confirmation/README.md) for the exact decision rules. All participant means for the primary corrected model across all five datasets and three starts reproduced within 0.000000011 nats using CPU evaluation and separate calibration code.

[Opened scores](metrics.csv) · [Contrasts](tests.csv) · [Independent numerical replay](cpu.log). Perplexity exponentiates average loss. In CSV output the columns for tuning and the alignment decomposition describe the centered predictor and its controls, repeated across the comparison rows.
