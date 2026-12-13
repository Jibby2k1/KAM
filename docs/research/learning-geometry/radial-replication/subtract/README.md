# Signed training improves prediction on a new publisher

Allowing the current token to receive negative weight improved next-token prediction a little under both attention rules. The improvement survived comparison with two simpler ways to suppress the same token. **The trained models used negative weights, yet the experiment did not show that they needed those weights at inference.**

![Frequency of subtraction and relative loss savings](split.png)

## How large is the gain?

| Variant | Dot perplexity | Radial perplexity |
|---|---:|---:|
| Local | 101.82 | 101.70 |
| Learned bias | 101.80 | 101.67 |
| Clamped from initialization | 101.74 | 101.60 |
| Signed | **101.52** | **101.39** |

Each signed model beat its three corresponding baselines in every one of 24 paired fits on both calibrated loss and correct-token log rank. Both scoring rules passed the transfer criterion. The relative improvement in perplexity over local was roughly 0.3%. Both the dot and radial versions benefit, so the result supports a shared modification. It cannot establish a general advantage of radial attention.

| Signed loss saving in millinats per token | Dot | Radial |
|---|---:|---:|
| Against local | 2.95 [2.02, 3.76] | 3.09 [1.94, 3.96] |
| Against clamped | 2.16 [1.36, 2.79] | 2.13 [1.22, 2.82] |
| Against bias | 2.71 [1.80, 3.53] | 2.74 [1.52, 3.70] |

Dropping any one of 72 publication months left the savings over local between 2.92 and 2.98 millinats for dot and between 3.06 and 3.13 for radial. The [full table](scores.csv) includes uncalibrated loss, top-one accuracy and mean reciprocal rank.

## When did subtraction emerge?

At update 128, the signed dot model assigned negative weight to its current token in 9.92% of second-layer head decisions. Radial did so in 12.01%. By update 2,048 those shares were 24.96% and 26.56%. First-layer shares ended at 7.64% and 9.08%. These fractions average equally over heads, positions, papers and fits. They measure how often the effective weight crossed zero, independently of how much the output moved.

![Learning curves and one-layer interventions](timing.png)

By update 512 the mean loss advantage over training with a clamp was already 1.72 millinats for dot and 1.79 for radial. These [intermediate differences](gap.csv) are descriptive.

## Does prediction still require negative weights?

| Frozen intervention | Dot loss change | Radial loss change |
|---|---:|---:|
| Clamp layer 1 | +0.19 [−0.50, 0.71] | −0.05 [−0.51, 0.30] |
| Clamp layer 2 | −1.41 [−2.85, 0.01] | −1.06 [−2.63, 0.52] |

Positive values mean removing negative weights hurt. All four adjusted intervals include zero. On layer two, removal was actually less costly than the matched rotation by 2.60 millinats for dot and 2.35 for radial. Neither model passed the registered mechanism test.

The results are consistent with signed weights affecting what the model learns. The training comparison changes both layers, while the frozen intervention changes one at a time. Compensation between layers remains possible. The evidence does not show equivalence after removal or identify whether forward values or gradients account for the training gain.

## What exactly changed?

The [earlier exploratory finding](../signed-gate/README.md) was that every current-token gate ended up negative. The effective weight can still be positive. Write w for the original probability on the current token and c for the gate. Its new weight is w + c(1 − w). At c = −0.25 the boundary is w = 0.20. A head starting at 40% ends at 25%. One starting at 10% ends at −12.5%.

[Move the boundary yourself](https://www.raulv.dev/KAM/subtract-lab.html) · [Read the derivation and 14 Lean theorems](proof/README.md)

All four variants use three visible positions per layer. Plain local attention is the baseline. The other three variants have six extra scalar parameters, one per head, initialized at zero. The signed variant follows the rule above. The clamped variant removes any negative weight and redistributes mass over earlier tokens in their original proportions. The bias variant adds a learned number to the current logit before softmax. It can suppress a token without assigning it a negative weight. The modified arms compute the same candidate branches before selecting an output. The plain baseline does less work.

## Reading the interventions

We also used each trained signed model with weights and temperature held fixed. In one layer at a time, we clamped only the negative current weights. We compared this with an intervention on exactly the same rows that rotates each correction by 90 degrees before adding it. Both interventions have the same length at each head before projection. They may have different lengths after projection. We restored the unmodified model between layers and checked its losses. A comparison against the intact model measures dependence. The rotation asks whether the particular direction matters more than an equally large perturbation. Neither can replace the comparison with retraining.

## Design

The [new publisher panel](SOURCE.md) contains 1,024 World Bank working paper abstracts. Each supplies one 151-token window and 150 predictions, for 153,600 targets per fit. All 192 models trained for 2,048 updates on 9,830,400 next-token targets per fit, with six new initializations crossed with four new batch orders. A single temperature per model was fitted on separate development text. All scores use the final update. Perplexity is the exponential of mean calibrated loss.

The [registered rule](PLAN.md) uses 50,000 paired bootstrap draws over initializations, orders and papers with two-sided Bonferroni adjustment over 20 contrasts. A win requires positive lower bounds for the required metrics, every order mean positive and at least five common favorable starts. Transfer additionally requires at least one millinat per token over plain local attention. The signed mechanism also requires beating both simpler alternatives and a directional frozen effect against both references in at least one layer. We did not register a direct radial versus dot test. Papers from a single publisher can be related. The intervals do not measure uncertainty across publishers.

[Scores](scores.csv) · [Tests](tests.csv) · [Paired fits](cells.csv) · [Interventions](interventions.csv) · [Head geometry](geometry.csv) · [Learning curves](curve.csv) · [Month sensitivity](sensitivity.csv) · [Independent checks](audit.log)

Only aggregate results and code are public. Replaying the training and audit requires private inputs and receipts.

HPG jobs 55538470–55538477 completed on eight L4s in 7,240 summed GPU seconds. All 144 modified fits matched the corresponding initial local scores, development calibration, common parameters and batch order. A second calculation reproduced all 20 estimates and 40 interval endpoints.
