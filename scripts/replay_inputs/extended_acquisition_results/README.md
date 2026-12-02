# Matched six-skill acquisition and 80-token transfer

Five paired fit seeds train K1 (learned bank), K0 (fixed bank), T1 (widened dot) and T0 (shared dot backbone) on the same balanced generated streams. Each fit receives 294,912 labels at 48 tokens. K1 and T1 have 69,490 and 69,380 parameters. The test uses 1,024 matched examples per skill and width. A separate 80-token panel changes the latent hazard and emission reliability, and shifts the allowed regression slopes. The exact Bayes filter and interpolation provide reference values. [Frozen original protocol](../../../docs/research/LEARNING_DYNAMICS.md#ld01-e004--measure-acquisition-of-hidden-regimes-and-unseen-functions)

| 80-token held test | T0 | T1 | K0 | K1 |
| --- | ---: | ---: | ---: | ---: |
| Transition accuracy | 20.62% | 20.21% | 19.86% | 20.20% |
| Delayed-copy accuracy | 98.38% | 98.98% | 98.73% | 96.99% |
| Association accuracy | 74.20% | 79.18% | 74.34% | 74.34% |
| Composition accuracy | 12.68% | 12.58% | 12.36% | 12.66% |
| Hidden-regime excess log loss, nats ↓ | 0.02007 | 0.02102 | 0.02015 | 0.01997 |
| Unseen-function normalized MSE ↓ | 0.12770 | 0.17344 | 0.12355 | 0.12302 |

The two registered K1-minus-T1 effects at 80 tokens are **−0.00105 [−0.00555, +0.00337]** excess nats and **−0.05041 [−0.15129, +0.01698]** normalized MSE. The intervals resample paired fit seeds and test episodes. Three seeds favor K1 for the filter and four for regression. Neither task passes its full practical criterion. The earlier T1 checkpoint selected for estimated arithmetic gives **−0.00078 [−0.00527, +0.00430]** and **−0.05152 [−0.15021, +0.01100]**. Equal physical batch updates and estimated matrix work are separate comparisons.

![The two 80-token fitted-seed intervals cross zero. The bank is slightly ahead in average hidden-state excess log loss and unseen regression squared error.](../../../docs/demo/media/six-skill-held-transfer.png)

The learned-bank regression point estimate is close to K0 and T0. Clamping its fitted banks changes 80-token excess loss by **+0.000003** and normalized MSE by **−0.000012** for native minus clamped. The interval on the latter excludes zero at this tiny scale. At width 48 the secondary regression difference against widened dot is **−0.08527 [−0.22251, −0.00527]**. Its small native-minus-clamped effect and similar smaller-backbone score leave the role of persistent memory unresolved. Under the shifted width-80 panel, both primary metric intervals span zero. All 11 comparable untied acquisition-order pairs agree at each width. Many skill contrasts have tied or censored threshold ages.

Median K1 and widened-dot fitting time is **16.646 / 12.979 seconds** on NVIDIA L4, giving a **1.283×** ratio. CUDA allocator peaks are **190.0 / 186.5 MB**. The relative wall numbers are descriptive, with one separate allocation per arm and seed. The scope is the tested 69K generated-task decoder.

**Receipts.** HPG jobs `53636804`, `53636805` and `53636916` supply 20 successful cells. Two earlier cells halted at import and completed on the targeted retry. The independent CPU replay `53774977` completes in 29 seconds after restoring the original fit environment. It applies the frozen analysis to the exact 20 on-cluster fit receipts. The published aggregate has the model-level and paired-seed summaries. Run `python3 -B verify_aggregate.py` to check the original pins, 42 mean contrasts, the two registered decisions and the timing ratio. Resampling intervals require the retained HPG receipts.

[Aggregate results](aggregate.json) · [Frozen manifest](manifest.json) · [Independent receipt checks](independent-verification.json) · [Checksums](SHA256SUMS)
