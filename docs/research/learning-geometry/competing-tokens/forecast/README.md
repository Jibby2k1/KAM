# Predicting sensitivity from earlier text

**A previous batch predicts how sensitive a model is along a direction. It is a poor guide to which way to move.** On fresh CNN/DailyMail articles, previous-batch KL ranked equal-distance directions correctly 94.6% of the time for dot and 91.3% for radial when we averaged opposite moves. For the forward move alone, accuracy fell to 49.7% and 56.0%. These are diagnostic forecasts on deliberately perturbed updates. They establish no gain in training quality or advantage for radial attention.

![Forecast errors and directional accuracy](forecast.png)

Each small dot shows one training start, and diamonds show means. Purple crosses show how the previous-batch predictor performed on the forward move alone. Current KL and previous KL measure prediction changes on the current and previous batches of text. Squared distance ties at matched lengths, scoring 50%.

## What was forecast?

Take an ordinary AdamW update. From its endpoint, move a fixed distance in one direction, then measure what would have happened moving the same distance in the opposite direction. Average the two next-batch loss changes. This reflected cost cancels the local slope. We estimate it from changes in output probabilities on earlier text.

| Stream | Attention | Distance MAE | Current KL MAE | Prior KL MAE | Prior KL order | Forward order |
|---|---|---:|---:|---:|---:|---:|
| Replay | Dot | .003608 | .000480 | .000475 | 96.53% | 51.39% |
| Replay | Radial | .003475 | .000595 | .000571 | 96.27% | 51.82% |
| Fresh | Dot | .013675 | .004187 | .003458 | 94.62% | 49.74% |
| Fresh | Radial | .006039 | .001737 | .001133 | 91.32% | 55.99% |

Mean absolute error (MAE) is in millinats per token. All 36 starts had lower reflected MAE with calibrated prior KL than with calibrated squared distance. On fresh text the adjusted lower bounds for error saved were .004159 dot and .002095 radial. Corresponding bounds for ordering accuracy were 92.45% and 89.50%. After common random sign flips, fresh ordering accuracy was 56.25% and 55.47%. Both cohorts passed the registered reflected-cost rule.

**Calibration has limits.** Unscaled prior KL gave even lower fresh MAE (.001702 dot and .000987 radial). The theoretical floor for any shared estimate at equal distance was .001458 and .001032. Calibrated prior KL beat the floor for 3/9 and 6/9 fresh starts respectively. It beat the fitted distance baseline more consistently than it beat this hindsight bound.

**Choosing a step is harder.** Comparing the same calibrated forecast with forward loss on fresh text, MAE increased relative to distance from .06830 to .07196 for dot and from .05911 to .06104 for radial. As an extra check, choosing the smaller previous KL cost .01066 and .00904 millinats more than always taking the confidence displacement. That fixed rule picked the cheaper forward move 66.75% and 66.06% of the time. Neither choice rule was used to train a model. The forward move includes a signed first-order effect that the reflected target cancels.

## From matching distances to forecasting loss

The [original comparison](positions.md) changed either confidence in the correct token or the distribution over other tokens. We matched the information change at each token. The resulting AdamW proposals still landed at different distances from the unmodified AdamW endpoint. The reason is geometric. Two steps of length one can point in almost the same direction or point away from each other. Their endpoints can be anywhere from zero to two units apart.

![Forward step at two matched distances](matched.png)

In the exceptional radial run 15002, the difference in next-batch loss was −.001400 millinats per token using the original displacements. Rescaling both directions to the confidence distance gave +.027561. Using the alternatives distance gave +.018757. All 18 start averages were positive at both matched distances in this replay. Rescaling changes the intervention. The original transfer criterion remains failed.

### Why reflection helps

Write F(t) for the loss difference between two directions after moving a fraction t of the way from the unmodified endpoint. The average of F(t) and F(−t) keeps the part that survives reversal. Half their difference keeps the part that changes sign. For a cubic polynomial the average is exactly the quadratic term.

In the selected run the odd part at full displacement was +.010224 and the even part was −.011625. The resulting negative sign persisted with higher-precision loss accumulation. The even term at half displacement, multiplied by four, was −.011604. This is consistent with local quadratic scaling. It does not identify the full Hessian.

Crossing both directions with both lengths splits the even difference exactly. Averaging row differences at fixed lengths gave −.004659 from direction. Averaging column differences at fixed directions gave −.006965 from distance. Common random coordinate sign flips preserved lengths up to rounding and reduced both contributions to less than .000005 in magnitude. The diagnostic was mixed under its prespecified rule.

### What can be known before seeing the next target?

For old and new predictive probabilities p and q, target y and logit change δ, the exact change in token loss is

    −log q(y) + log p(y) = KL(p || q) + Σ p(i) δ(i) − δ(y).

Subtracting the two log-softmax expressions proves the identity. The first term measures how much the predictions moved. The second measures the change in the target logit relative to the average under p. Reflection cancels the second term when logits vary linearly along the displacement. Real networks can leave a residual.

In the selected run the next-batch KL difference accounted for −.011499 of the −.011625 even contrast. That number uses the next batch itself. To test whether the geometry is predictable we measured KL on a previous batch of text instead.

### A limit for distance alone

At a fixed distance any distance-only predictor must output the same value p for directions with true costs a and b. By the triangle inequality,

    (|a − p| + |b − p|) / 2 ≥ |a − b| / 2.

The bound is sharp. Picking a as the prediction attains it in hindsight. A predictor below this floor on a given pair has to rank the directions correctly on that pair. The aggregate floor averages these pair-specific lower bounds. Ranking accuracy alone cannot establish a useful loss estimate.

[Symmetry proof](Symmetry.lean) · [audit](Symmetry.audit) · [Distance and loss identities](Radius.lean) · [audit](Radius.audit) · [Forecast bound](Forecast.lean) · [audit](Forecast.audit)

The formal statements cover finite algebra, polynomial scaling under the stated assumption, normalized weights with supplied logit offsets and absolute-error inequalities. They do not prove any empirical forecast performance.

## Measurement and replay

Each cohort uses 16,384 screened prefixes of 151 tokens from [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0). Replay used training shard 0 and replication used shard 1 with new starts and article order. We excluded exact article hashes and shared runs of 32 tokens from screened prefixes. Near duplicates remain possible. Each stream trains its own small models. This tests recurrence within a collection.

We used nine paired starts per architecture per stream. At each of 48 frozen points per training history, the ordinary AdamW endpoint is the center. We crossed two directions and two distances. Each prediction uses either squared distance or forward KL from the center averaged over the positive and negative displacement, evaluated on the previous or current batch. We fitted a nonnegative scale through zero separately per predictor, architecture and start on probes 1–16 using both histories. The scale stayed fixed for probes 17–48. No future loss was used for choosing a training update.

A stream passed only if the previous-batch forecast reduced mean absolute error for every start in both architectures, ordered the equal-distance pairs above chance, and cleared all four one-sided lower bounds. We resampled eight contiguous four-probe time blocks jointly 20,000 times per stream, using .05/4 lower tails. These intervals condition on the starts and shared stream. The 1,152 ordering decisions per architecture and stream share training histories and text. They are dependent. The common-prediction floor and comparison with a fixed direction are additional diagnostics.

[Protocol](PLAN.md) · [Training excerpt](science.py) · [Interventions](jac.py) · [Measurements](cohorts.npz) · [Forecast](forecast.py) · [Reproduction](reproduce.py) · [Scope checks](scope.py) · [Figure](plot.py)

Run `python reproduce.py` and `python scope.py` with NumPy in this folder. Run `python plot.py` with Matplotlib. The archive holds batch statistics without text or model weights. The training excerpts require the original inputs and environment. The measurement axes are cohort, architecture, start, probe, history, sign-mask control, direction, distance, reflection and statistic. Statistics are next loss change, next KL, intended distance, current KL and previous KL in that order. Loss and KL are in nats before conversion. The symmetry table contains per-start linear prediction, forward contrast, even part, odd part, odd remainder, four times the half-scale even part and its difference from the full even part in millinats per token.
