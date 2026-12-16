# One more reading helps on every sensor panel

A table trained on the last **two** acceleration-change symbols improved next-symbol log loss over a table using only the latest symbol for every evaluated wearer on five previously examined datasets. The signal in older readings is real on these panels. A neural predictor has to compete with a table that can use that signal too.

![Paired log-loss savings of regularized counts. They beat the latest-symbol table everywhere. They beat the centered neural model on HAR70+, lose on MHEALTH and Phone, and have uncertain differences elsewhere.](counts.png)

## What did a longer count history buy?

Each source uses its own calibration participants. The count model chooses how far back to look and how much weight to give shorter histories by predicting each calibration participant from the others. We then refit the counts on all calibration people. Positive numbers below mean fewer millinats of loss per prediction for the selected count model. The centered comparator combines a frozen phone-trained student with the same local latest-symbol transition table.

| Source | Evaluation people / targets | Chosen depth / weight | Saved vs latest symbol | Saved vs centered student |
|---|---:|---:|---:|---:|
| HAR70+ | 16 / 89,584 | 4 / 32 | +175.88 [150.23, 202.32] | **+106.32 [86.45, 129.76]** |
| MotionSense | 22 / 135,168 | 2 / 32 | +84.97 [76.95, 93.66] | −9.05 [−19.40, 1.57] |
| MHEALTH | 8 / 111,960 | 4 / 128 | +41.32 [34.54, 47.73] | **−13.14 [−19.89, −5.57]** |
| Daily and Sports | 6 / 53,760 | 2 / 32 | +94.95 [79.27, 107.84] | +5.80 [−15.78, 20.37] |
| Phone | 6 / 8,168 | 2 / 32 | +48.67 [41.54, 54.92] | **−105.16 [−122.68, −89.66]** |

On HAR70+ perplexity fell from 7.70 to 6.46 and top-one accuracy rose from 32.65% to 38.69% relative to the latest-symbol table. The centered student reached 7.19 and 33.82%. A sensitivity check excluded 837 later HAR70+ windows with repeated 32-symbol sequences, which can arise in low-variation stretches. Across the remaining 82,888 targets the counts still saved 98.77 [78.36, 123.80] millinats relative to the student. On Phone and MHEALTH the centered student led on loss. Neither system consistently beat the other across sources.

## Does the previous symbol matter?

The same fixed two-symbol rule with weight 128 passed on all five sources, without choosing a depth or weight per dataset. To test alignment, keep the latest symbol, prediction position and wearer fixed. Permute the previous symbol among matching rows. We computed the exact expected loss over such permutations, allowing a row to keep its own earlier symbol.

| Source | Fixed two-symbol savings vs latest symbol | Savings vs permuted earlier symbol |
|---|---:|---:|
| HAR70+ | +111.87 | +142.99 |
| MotionSense | +65.03 | +79.55 |
| MHEALTH | +36.78 | +62.07 |
| Daily and Sports | +80.98 | +113.96 |
| Phone | +30.77 | +32.86 |

The correct alignment helped for all 58 participant records across the five full panels. Permutation is an offline diagnostic. It uses other evaluation histories and can create atypical combinations. It supports predictive dependence on older observations, with no claim of a causal law for the sensor or the wearer.

## How to reproduce the comparisons

Predict one of 16 acceleration-change bins at zero-based indices 9, 16, 24, 32, 40, 48, 56 and 64 in each existing 65-symbol window. Use these same eight targets to fit counts on calibration people only. Pool their observed counts. Never update them on held people. Phone uses three calibration wearers. All other sources use two. Keep the original bin thresholds fixed throughout calibration cross-validation.

For the marginal and the one-symbol transition baseline, add 0.5 counts per output. For a longer observed history h and next symbol y, use

    P(y | h) = [count(h,y) + A P(y | shorter suffix)] / [count(h) + A].

An unseen history inherits the shorter forecast. For the selected arm, choose the lowest equal-person validation loss among depth one and depths two through four with A in {8, 32, 128, 512, 2048}. Use the same A at each longer depth, favoring shallower counts then larger A at ties. For the Witten–Bell comparison above the common depth-one base, use the number of distinct observed next symbols after h for A. That depth-four variant lost to the latest-symbol table on every source. More history alone does not ensure improvement.

The centered predictor uses the frozen split student trained on the joint dot model's probabilities. It adds the student's score deviations from the calibration mean for each latest symbol, multiplied by a calibration-fitted scalar, to the log probabilities of the latest-symbol table. Its training data and compute differ from those of the count model. This comparison cannot isolate architectural effects.

## Uncertainty and audit

Average predictions within each wearer, then average wearers equally. Average the three neural starts before wearer resampling. Deterministic counts are fit once. Use 50,000 paired participant bootstrap draws with seed 15158 and five-source Bonferroni-adjusted 95% percentile intervals within each comparison family. MotionSense entered before scoring with the five-source adjustment. Results condition on these calibration people and fits. Small samples and repeated use of the panels limit broader inference.

Practical wins require at least five millinats of mean advantage, a positive adjusted lower bound in the winning direction and a strict majority of participants. For comparisons with the centered student, all three start-level effects must agree in sign. The alignment check requires a positive adjusted lower bound and majority without a minimum size. The strict view is descriptive.

[Metrics](metrics.csv) · [Paired tests](tests.csv) · [Calibration selection](selection.csv) · [Audit](audit.log). CSV loss units are nats. An independent tuple-based check reproduced every calibration selection score, 444 wearer-level model scores and accuracies, and 74 expected permutation losses within 10⁻¹². The original one-symbol NLL and accuracy also replayed within 10⁻¹².
