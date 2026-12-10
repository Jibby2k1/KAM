# Fit-only gradient alignment at embedding initialization

At a common tied initial predictor, the calibration uses separate gradients for effective input and output tables. Compare three orthonormal four-direction spans: leading calibration singular directions, random directions, and the learned directions shuffled within token-length and frequency bins. All compact variants start with identical logits and take the same one AdamW step on 48 calibration hosts. The separate audit uses 48 other hosts within the training partition and three paired initialization seeds.

| Span | Input audit gradient captured | Output audit gradient captured |
| --- | ---: | ---: |
| Aligned | 74.68% | 91.21% |
| Random | 0.23% | 0.17% |
| Shuffled | 2.07% | 5.63% |

The pilot advances under the locked rule. The aligned span improves first-update audit log loss over both compact controls in all seeds. The projection measurements quantify retained squared gradients and the loss measurement uses an actual AdamW step. Generalization beyond the fit partition and durability through training remain open. [Subspace derivation and Lean proof](CALIBRATION_SUBSPACE_ENERGY.md)

| Paired contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| input/aligned-v-random | +0.74453 | [+0.70831, +0.77953] |
| input/aligned-v-shuffled | +0.72617 | [+0.68143, +0.76866] |
| loss/aligned-v-random | +0.01031 | [+0.00978, +0.01091] |
| loss/aligned-v-shuffled | +0.00767 | [+0.00306, +0.01034] |
| output/aligned-v-random | +0.91034 | [+0.89470, +0.92270] |
| output/aligned-v-shuffled | +0.85579 | [+0.74731, +0.91646] |

The loss contrasts use bits per raw byte. The projection contrasts use shares of squared gradient. The simultaneous family uses 10,000 paired host-and-seed resamples across all six contrasts.
