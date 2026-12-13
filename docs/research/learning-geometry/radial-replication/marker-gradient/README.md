# Early supervision changed the weights. Late supervision hurt prediction on XSum.

**The clearest effect on the learned vector came early. The clearest cost to prediction came later.** Applying marker supervision only during the first 256 of 2,048 updates left the final vector 47–56% shorter than with a detached reader in every paired start. Yet no early comparison passed the prediction test. Applying supervision during the remaining updates increased next-token loss on XSum in both architectures, whether or not the model had received it earlier. The arXiv intervals included zero.

![Two training trajectories and paired loss contrasts](timing.png)

On XSum, adding late supervision without earlier supervision cost 3.60 millinats per target in dot attention and 3.94 in radial attention. With earlier supervision, it cost 2.81 and 3.48 respectively. Those costs translate to about 0.28–0.39% higher perplexity. Neither source by itself meets the criterion for a shared claim. The interaction intervals all included zero, leaving any departure from additive effects unresolved. A direct early-versus-late comparison was outside the plan. Different pass rates alone cannot establish which period costs more.

## What changed inside the decoder?

| Schedule | Final vector length, dot / radial | Marker accuracy across panels | Loss increase when vector disabled, millinats |
|---|---:|---:|---:|
| Detached | 1.779 / 1.786 | 75.2–76.0% | 22.10–38.22 |
| Always | 0.817 / 0.818 | 98.7–99.8% | 1.63–4.45 |
| Early only | 0.861 / 0.863 | 97.4–97.7% | 1.94–5.60 |
| Late only | 1.422 / 1.421 | 98.2–98.6% | 5.81–16.50 |
| Rotated | 1.478 / 1.473 | 97.8–97.9% | 13.92–22.15 |

The supervised decoder became much easier to read while depending less on the explicit marker vector. Disabling the vector changes the input distribution inside an already fitted model. The damage measures sensitivity to removal and need not equal the gain from training with that component.

The rotated gradient was orthogonal to the original auxiliary gradient and language gradient at the injection point. It still carried information about the marker. Its reader reached about 98% accuracy. The always-supervised model had a lower average loss than the rotated control in all four cells, with all intervals including zero. We cannot isolate harm specific to the supervised direction. A fixed rotation is an imperfect control for an uninformative perturbation.

[Gradient geometry and sign guarantees](sign/README.md) · [Earlier marker study](../late-gate/README.md)

## What changed in training?

The spelling rule gives a one-bit marker when neighboring embeddings are combined. We add the same trainable 192-dimensional vector at those positions after the first block. All five schedules get the true bit during training and evaluation. All train a linear reader to identify the bit. The reader’s own optimizer is active throughout. Only the extra gradient from that reader into block one varies.

| Schedule | Updates 1–256 | Updates 257–2,048 |
|---|---|---|
| L | Off | Off |
| H | On | On |
| E | On | Off |
| T | Off | On |
| O | Rotated | Rotated |

The extra gradient has 10% of the next-token gradient norm at the first block output. For O, rotate feature channels by 73, remove the components along both the language and reader gradients, and rescale. Orthogonality holds across the batch at that layer. It need not hold after backpropagation through the model, gradient clipping or Adam.

Each architecture used nine paired starts and 9,830,400 next-token exposures per fit. These are the same previously scored XSum and arXiv panels with 2,048 articles per panel and 150 targets per article. The earlier L and H comparisons are replays. E, T and O add new controls. No independent replication is implied.

## All planned contrasts

Positive means the first schedule cost more. Each entry gives extra millinats per target, adjusted interval and number of positive starts out of nine. A star requires eight positive starts and an adjusted lower limit above zero. Intervals use 60,000 paired crossed draws of starts and 64 contiguous article blocks per source with two-sided Bonferroni adjustment across 32 contrasts. Interaction is H − E − T + L.

| Contrast | Dot XSum | Dot arXiv | Radial XSum | Radial arXiv |
|---|---:|---:|---:|---:|
| E-L | +4.87 [-6.35, 14.28] · 7 | +7.04 [-7.85, 21.77] · 6 | +4.13 [-3.42, 11.00] · 6 | +2.50 [-10.89, 16.01] · 5 |
| H-T | +4.08 [-6.91, 13.54] · 7 | +5.02 [-11.00, 20.83] · 5 | +3.67 [-2.90, 11.04] · 4 | +1.75 [-14.03, 16.62] · 5 |
| T-L | +3.60 [1.88, 5.22] · 9 ★ | +3.20 [-0.42, 7.19] · 7 | +3.94 [0.90, 7.38] · 8 ★ | +2.39 [-3.20, 6.49] · 6 |
| H-E | +2.81 [1.27, 4.48] · 9 ★ | +1.17 [-0.13, 2.43] · 7 | +3.48 [1.91, 5.12] · 9 ★ | +1.64 [-0.96, 3.83] · 6 |
| H-O | -2.27 [-15.43, 6.14] · 4 | -5.64 [-32.92, 17.00] · 3 | -22.50 [-46.31, 1.46] · 1 | -3.72 [-21.99, 23.03] · 3 |
| H-L | +7.67 [-3.35, 16.22] · 8 | +8.22 [-6.70, 23.60] · 6 | +7.61 [0.43, 14.47] · 7 | +4.14 [-10.00, 18.64] · 5 |
| O-L | +9.94 [-3.16, 25.03] · 7 | +13.85 [-10.97, 37.69] · 7 | +30.11 [7.42, 52.14] · 8 ★ | +7.86 [-9.89, 23.10] · 7 |
| interaction | -0.79 [-2.01, 0.51] · 2 | -2.03 [-5.68, 1.03] · 3 | -0.46 [-4.20, 3.03] · 4 | -0.75 [-5.64, 5.48] · 3 |

## Verification

Ninety main fits, including 36 exact baseline replays. We verified 36 pairs of identical decoder, reader and Adam histories through update 256. The H records contained exact-marker loss and predicted-marker top-one, so 18 supplementary H replays recovered exact-marker top-one. We checked every shared trajectory, parameter hash and evaluation block, including exact loss. The replays contribute no new independent observations.

An independent auditor initially required bitwise agreement for the rotated and unrotated norm ratios. Rotation changed the rounded ratio by about 7.45 × 10⁻⁹ at the first mismatch. The audit now compares the six common first-step fields exactly, retaining the original per-step norm tolerance for the rotated ratio. No statistical rule changed. The independent computation verified all 40 score summaries and all 32 contrasts.

[Protocol](PLAN.md) · [All scores](scores.csv) · [Contrasts](tests.csv) · [Training histories](training.csv) · [Independent verification](independent.log). The source scripts expect the original private training arrays and receipt directories. The CSV files contain aggregate results.

[Final vector lengths](norms.csv) report the endpoint for every fit. The figure shows 32-update averages before parameter updates. The norms describe the fitted parameterization and may change under a reparameterization.
