# Do large turns survive when gradients combine?

In the first layer, the key penalty turned 41.0% of gradients by more than 45° under ordinary training and 72.8% after training with reflection. Those keys carried 38.2% and 63.3% of squared gradient length, yet received 35.7% and 36.3% of attention. The change survived aggregation into shared weights in all nine paired starts. The earlier prediction tests found no consistent advantage across domains.

![Training paths](turns.png)

## What reached the shared weights?

The key penalty changed the local gradient in different ways along the two training paths. We measured both candidate gradients on each path before applying the intervention. We then asked whether their difference was still visible after summing token contributions into key projection weights.

| Last 512 updates | Full training | Reflected training | Paired change [adjusted interval] |
|---|---:|---:|---:|
| Keys turning over 45° | 40.95% | 72.77% | +31.81 points [30.80, 33.01] |
| Their share of squared gradient length | 38.19% | 63.30% | +25.10 points [17.17, 36.87] |
| Cosine loss at shared key weights | 0.240 | 0.513 | +0.273 [0.213, 0.349] |
| Sign contribution minus remaining loss | 0.052 | 0.458 | +0.406 [0.376, 0.438] |
| Mean local cosine loss | 0.277 | 0.589 | +0.311 [0.296, 0.328] |

All five changes were positive in nine of nine starts. Both registered mechanism criteria passed. The sign contribution increased from 0.165 to 0.523 while the remainder fell from 0.112 to 0.065. Opposite projections along the key explain more than the net increase in misalignment. Descriptively, turns past 90° rose from 0.56% to 15.09%.

The gap in attention share was only 0.58 percentage points. That comparison is descriptive. The sets of keys crossing the threshold can differ between paths. These results show why an attention map alone is insufficient to identify which positions dominate gradient energy. They leave the effect of optimizer state and downstream compensation open.

## Numerical correction

Our earlier [conditional estimate](bound/README.md) put a lower bound of 17.24% on the reflected turn rate. The actual rate was 72.77%. All 18 replays satisfied the lower bounds. Recomputing the bound on double reductions with measured vector zeros gives 17.33% for reflection. The maximum absolute mean cosine difference from the previous implementation was 0.000445, larger than the earlier assumed 0.00001 slack. For every reflected start the revised cosine was lower, so the one-sided upper constraint used in the proof held. [Precision by start](precision.csv)

Across all 2,048 updates, 162,939 of 265,420,800 reflected observations had a zero single-precision norm for the full gradient. Only 295 had all stored components equal to zero. The other 162,644 lost their measured length in the norm computation. Only one observation received zero total incoming attention. Under full training the one zero norm likewise had nonzero components. Neither statistic establishes a dead circuit. This audit cannot recover values already lost before the components were stored.

Eight HPG jobs used 809 L4 seconds. All original arrays, including training traces and predictions, replayed byte for byte. Independent verification covered 108 start summaries, 324 head summaries and all five paired decisions. Five separate [Jacobian checks](jacobian.py) matched automatic differentiation.

## A worked example

Pick a key pointing horizontally. Call the gradient through the dot product alone **x**. Restoring the derivative of the length penalty gives **y**. At the same incoming derivatives, only the horizontal component changes. The perpendicular part can have 63 coordinates here, yet all its information for this angle fits in one number, its length.

![One sign change with three different outcomes](sign.png)

For x = (1, h) and y = (−1, h) the dot product is h² − 1. Both squared lengths equal h² + 1. Setting h to √3, 1 or 1/√3 gives cosines ½, 0 and −½. The same horizontal change yields three different turns. [Move the vectors](https://www.raulv.dev/KAM/key-turn.html).

The [formal derivation](proof/README.md) splits the loss of alignment into opposite signs and the difference left after replacing both horizontal components by their absolute values. The latter includes numerical error and our convention of assigning zero cosine when a length vanishes. The [counting argument](bound/README.md) separately bounds the number of large turns from the mean cosine. Both proofs use real arithmetic.

## Why shared weights matter

Many token positions use one key projection. For a batch with normalized input rows H and candidate gradient rows X and Y, the weight gradients are XᵀH and YᵀH. Their angle can differ radically from the typical row angle. For example, let the inputs at two positions both equal 1. Use x₁ = (1, 1), y₁ = (−1, 1), x₂ = (−1, 1) and y₂ = (1, 1). Both local turns are right angles. Both sums are (0, 2). The shared weight sees no change at all.

The experiment computes a single cosine per start after concatenating the weight gradients across steps and heads. This weights large gradients more heavily. It measures the two candidate derivatives before any reflection, clipping, AdamW or bias update. It cannot tell us how much a trained model's output changes. See the [matched prediction comparison](../gradient-vector/README.md).

## Design and evidence

Eighteen replays used the same first-layer interventions and nine paired starts as the prior study. Each followed 2,048 updates of 32 sequences, 150 keys per sequence and three heads. Training with reflection flips the radial part of y before the weight gradient is computed. Both candidates here are measured *before* that flip at the current weights of each run. All panels were previously evaluated.

The primary interval spans the last 512 updates, with 7,372,800 observations per start and condition. Angle rates count all keys in the denominator. Zero vectors cannot count as turns. We used double reductions on single-precision gradient components. Key projection products used single precision. Energy is the sum of squared lengths of y on turning keys divided by the sum over all keys.

The [protocol](PLAN.md) specifies five paired comparisons, 200,000 bootstrap draws over nine starts and Bonferroni adjustment at family level 95%. Each decision also requires eight agreeing starts. Uncertainty concerns initialization under this fixed data order. Individual tokens, heads and updates are dependent. The controls replay existing trajectories, so this study supplies no fresh source test.

[Endpoints](tests.csv) · [Trajectories](by_start.csv) · [Heads](by_head.csv) · [Instrumentation](tap.py) · [Independent audit](verify.log)

The aggregate tables suffice for the plots. Full replay requires the original inputs and archived training records, excluded from the public package.
