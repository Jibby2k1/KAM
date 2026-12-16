# A model can use an interaction that another model can do without

On MHEALTH, a motion predictor lost 21.83 millinats per prediction when we reconstructed its scores from separately edited histories. A model trained from the start to combine those histories additively **beat the intact predictor by 2.49 millinats**. The same intact model appears in both comparisons.

![Joint attention compared with a reconstructed baseline and a trained split model across datasets, with training trajectories](comparison.png)

[Why a single reference can exaggerate the error](Projection.md) · [Teach an additive model on intact histories](../student/README.md)

## Two questions, two controls

1. **Does the trained model use a relationship between the two halves of a history?** Replace the joint scores by an [additive reconstruction](Trajectory.md) from the same weights. The reconstruction leaves every already additive score function unchanged. The joint model beats this replacement on both external sensors.
2. **Does a learner need joint computation to predict well?** Train a second model with the same parameters, initial values, target exposures and optimizer. It processes each four-symbol half separately, appending the same latest symbol to each. Its logits are additive by construction. This control removes most of the apparent advantage.

Positive values below mean joint dot saves log loss. All comparisons use update 128 and include separate calibration on disjoint people. One millinat is 0.001 nats per prediction.

| Source | People | Predictions per start | vs reconstruction, 8 references | vs reconstruction, 32 | vs trained additive, adjusted interval |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 8 | 111,960 | +23.45 | +21.83 | **−2.49** [−3.90, −0.96] |
| Daily and Sports | 6 | 53,760 | +23.11 | +17.76 | **+3.69** [0.85, 6.05] |
| Phone | 6 | 8,168 | +46.66 | insufficient references | **+20.25** [12.69, 26.99] |

Subtract the trained comparison from the reconstruction comparison. The intact model cancels, leaving the loss of the reconstruction minus the loss of the trained additive decoder. At 32 references this gap was **24.32 [17.43, 32.78]** on MHEALTH and **14.07 [8.74, 20.00]** on Sports. All three starts and all four adjusted lower bounds were positive across both reference counts and external sources. Changing the reference count alone did not explain the gap.

Before calibration, joint dot saved −25.46, −5.50 and +19.88 millinats against the trained additive decoder in the same row order. The primary rule required at least five millinats on each external sensor both before and after calibration, positive savings at each start and positive adjusted lower bounds. **Joint dot failed.** Replacing dot scores with radial scores in both architectures also failed the corresponding eight-comparison rule. The phone results are descriptive.

## What changed as the model learned?

On MHEALTH the root mean square size of the joint model's class-centered interaction grew from 0.016 at initialization to 0.069, 0.448, 0.715 and 1.033 at updates 8, 32, 64 and 128. The split model stayed below 0.000001. This diagnostic uses one reference on every seventeenth prediction. All loss and accuracy comparisons use every evaluation target. The [formal derivation](Theory.md) shows why the size alone cannot determine the sign of the gain.

## How to read the comparison

- Use the [motion task and participant splits](../motion-context/README.md). Predict one of 16 acceleration-change bins from nine symbols with original positions, scoring targets 9, 16, 24, 32, 40, 48, 56 and 64. Two calibration participants on each external dataset set quantile bins and fit score calibration. The phone training set has 21 people, with three other people for calibration.
- Train five two-layer decoders of 64,336 parameters each from each of three starts (3511–3513). Use 3,680 phone windows with 56 complete-history targets per window. Draw 256 windows with replacement per update, in microbatches of 32, using the same indices across arms. AdamW uses learning rate 0.002. Each fit sees 1,835,008 target exposures over 128 updates. The training schedule differs from the earlier context study.
- The joint model lets both halves attend within one causal stream. The split model averages normalized final representations before the shared linear classifier. The pooled variant averages before final normalization, allowing interaction through that normalization. Radial attention changes the numerator from q·k to q·k − ‖k‖²/2, equivalent under softmax to negative half squared distance. All scores use the same divisor √16. Split models process ten slots across two streams versus nine jointly. Training compute and information flow differ.
- For each predictor separately, fit a positive temperature multiplier and class offsets on calibration participants. Average held losses equally by person and start. Use 50,000 paired participant resamples (seed 1306) conditional on calibration and fits, with Bonferroni-adjusted 95% intervals within each primary family. The reconstruction comparison was a follow-up after training, with a separate four-contrast discrepancy check. All panels had previously been examined. Six or eight people give limited information on new populations.
- The laptop GPU completed 15 fits. CPU reference checks covered initialization gradients and trained native and spliced scores. All 1,500 participant summaries passed uniqueness checks. Reconstructing the additive model recovered its scores within numerical tolerance.

These tests distinguish using a relationship in one trained model from needing that capacity for good predictions. The split decoder is one constrained learner. Its optimization differs, and edited histories can be unusual. Neither the best possible additive predictor nor a general pretraining advantage follows from these results.

[Loss, perplexity, accuracy and geometry](metrics.csv) · [Paired tests](tests.csv) · [Same-weight reconstruction audit](paired.csv). CSV loss units are nats. The joint contrast is split minus joint loss, and radial contrasts are dot minus radial loss.
