# Why changing just one part of the update hurt prediction

For both dot attention and learned query splines, changing just the direction or just the length of query and key updates **raised mean loss on every sample**. Changing both lowered it on every sample. The models were trained from the same three starts on the same data. The four evaluation samples were held out of fitting and have been examined before.

![Two update choices and their joint effect](steps.png)

## How can two bad changes work together?

On Reuters with dot attention, using the current gradient direction alone cost 17.66 millinats per target. Tying the step length to the projection norm alone cost 3.95. Adding these costs predicts a loss increase of 21.61. The combined change actually saved 8.97. The gap is 30.58 millinats, **of which only 8.97 is a gain over AdamW**. A large interaction can reflect two poor intermediate choices.

A direction specifies where to move. Length specifies how far. Each move changes the next gradient, so these comparisons include the training path. They cannot separate the effects of momentum and coordinate scaling inside AdamW or identify why these choices worked together.

## Four training rules

| Arm | Direction | Length before learning rate |
|---|---|---|
| S | AdamW | Norm of the AdamW data update |
| G | Current gradient | Norm of the AdamW data update |
| A | AdamW | Fixed factor times block norm |
| R | Current gradient | Fixed factor times block norm |

Use the current optimizer state of each run. Match the initial AdamW length separately for each query and key projection including its bias. Keep decoupled weight decay and the rest of AdamW unchanged. The [parent comparison](../relative-step/) specifies models, sampling and training. We reused its S and R endpoints and trained 12 additional models for 512 steps each. Standard and relative controls reproduced the first 32 losses exactly. The hybrid steps were checked against their first-step references. Independent scoring reproduced the last eight windows in each of 96 cells.

## Results

Four middle columns show mean per-start perplexity. The last column reports the extra saving in millinats per target beyond adding the effects of the two separate changes.

| Sample | S | G | A | R | Extra saving and adjusted interval |
|---|---:|---:|---:|---:|---:|
| Europe PMC · Dot | 256.28 | 256.46 | 260.09 | 255.23 | 19.53 [2.10, 30.33] |
| Europe PMC · Spline | 256.28 | 256.39 | 259.74 | 255.19 | 18.08 [7.10, 26.74] |
| Kubernetes · Dot | 404.18 | 404.98 | 409.54 | 401.91 | 20.75 [-7.77, 43.22] |
| Kubernetes · Spline | 404.56 | 405.08 | 410.86 | 401.94 | 23.25 [8.35, 38.72] |
| Reuters · Dot | 38.84 | 39.53 | 39.00 | 38.49 | 30.58 [24.51, 36.25] |
| Reuters · Spline | 38.80 | 39.48 | 39.06 | 38.47 | 32.54 [27.01, 38.46] |
| BillSum · Dot | 17.25 | 17.43 | 17.35 | 17.05 | 27.33 [18.72, 37.80] |
| BillSum · Spline | 17.25 | 17.40 | 17.43 | 17.03 | 32.11 [24.38, 40.18] |

Write each letter for the corresponding negative log likelihood. Extra saving is (S−R) − (S−G) − (S−A), or G+A−S−R. This is the negative of the interaction column in the prespecified analysis. The sign favored combining the changes in all 24 paired comparisons. Seven of eight adjusted intervals excluded zero. These comparisons share training runs.

The direction contribution averaged across lengths is ((S−G)+(A−R))/2. The length contribution averaged across directions is ((S−A)+(G−R))/2. Their sum is S−R and their difference is A−G. To call a factor dominant we required positive adjusted lower bounds for its contribution and its advantage over the alternative, with all three starts favoring that advantage. Only length on Reuters with dot attention qualified. Neither factor dominated on both shifted samples for both models. No spline-specific advantage follows.

Intervals use 20,000 crossed paired resamples of starts and source units, with .025/32 in each tail across four effects and eight model/sample combinations. Europe PMC has six journals and 38,400 targets per start. Kubernetes has 82 connected groups and 15,000 targets. Reuters and BillSum each have 76,800 targets, resampled by window. Shared documents and few independent starts limit precision.

[Per-start loss, perplexity, accuracy, Brier and calibration](scores.csv) · [Adjusted comparisons in nats](tests.csv) · [Training diagnostics](dynamics.csv) · [Arithmetic and decision checks](check.py). Run the check with Python 3. D denotes dot and I denotes input-angle splines. Calibration uses 15 equal-width top-label bins.
