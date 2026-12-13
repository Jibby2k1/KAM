# First versus second training pass

**No consistent winner** under the [paired decision rule](PLAN.md). Positive timing favors first-only over second-only. Early and late denote the first and second pass. Each decision requires both metrics. This is a diagnostic on previously evaluated documents.

| Contrast | Loss saving in millinats [adjusted interval] | Log rank saving × 1000 [adjusted interval] | Decision |
|---|---:|---:|---|
| dot-early | 0.540 [0.161, 1.070] | 0.536 [0.073, 1.039] | unresolved |
| dot-late | 1.401 [0.532, 2.355] | 1.082 [0.360, 1.670] | positive |
| dot-interaction | 0.278 [-0.396, 0.883] | -0.213 [-0.822, 0.455] | unresolved |
| dot-only | 0.680 [0.333, 0.993] | 0.430 [0.006, 0.836] | unresolved |
| dot-timing | -0.861 [-1.511, -0.181] | -0.545 [-1.062, 0.022] | unresolved |
| radial-early | 0.701 [0.209, 1.095] | 0.643 [0.238, 1.075] | unresolved |
| radial-late | 1.309 [0.271, 2.236] | 1.147 [0.625, 1.575] | positive |
| radial-interaction | 0.186 [-0.585, 0.920] | -0.198 [-0.641, 0.262] | unresolved |
| radial-only | 0.794 [0.321, 1.161] | 0.544 [0.095, 0.972] | unresolved |
| radial-timing | -0.608 [-1.476, 0.201] | -0.504 [-1.072, 0.019] | unresolved |

[Absolute scores](scores.csv) · [Paired tests](tests.csv)

Averaging over the first pass, allowing signed weights in the second reduced loss by 1.401 millinats for dot and 1.309 for radial. The corresponding first-pass estimates were positive but below the one-millinat threshold. A significant effect in one pass does not imply a significant difference between passes. The direct timing test did not pass for either scorer. All 96 switched models reproduced their controls through update 1024. [Independent check](audit.log)

![Adjusted intervals by pass](intervals.png)

The top two rows compare signed versus clamped training in that pass, averaged over the other pass. The bottom row compares the two one-pass interventions directly. The plot shows loss alone. The decision also requires rank improvement.
