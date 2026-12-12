# Can a constrained readout improve a frozen model?

With the decoder frozen after 128 steps, the grouped head with byte-frequency training passed 32/32 Web checks and 20/32 science checks. It saved 20.95 and 29.27 millinats per native token against freezing alone. The equally sized token head with the same objective essentially tied it on compact science. Continuing full training scored better. Development panels only, 2,304 scoring windows per source.

[Predeclared comparisons](PLAN.md) · [All scores](results.json) · [Mechanism](MATH.md) · [Lean audit](GroupHead.audit)

![Readout learning](heads.png)

The body learned from 4,096 FineWeb windows. It then stayed fixed as each head saw the remaining 12,288 windows once. Scores average two architectures, nine paired starts and two encodings. Temperatures were fitted on separate groups at the freeze point and fixed for all arms. All panels were opened. The unit of resampling is a host or paper.

## Calibrated native loss

Nats per token, lower is better. The continued model trained every weight for all 512 updates and uses its own calibration. It is a reference for the cost of freezing early.

| Model | FineWeb | C4 | arXiv | PubMed |
|---|---:|---:|---:|---:|
| frozen | 3.77541 | 3.78355 | 4.07903 | 4.06003 |
| exposure | 3.77809 | 3.78622 | 4.04849 | 4.03369 |
| intercept | 3.77407 | 3.78259 | 4.07432 | 4.05473 |
| group | 3.75505 | 3.76370 | 4.07482 | 4.04493 |
| group+hist | 3.75439 | 3.76266 | 4.05565 | 4.02488 |
| random | 3.76079 | 3.76911 | 4.06904 | 4.04553 |
| random+hist | 3.76083 | 3.76896 | 4.06623 | 4.04166 |
| token | 3.75708 | 3.76685 | 4.06300 | 4.03420 |
| token+hist | 3.75701 | 3.76652 | 4.05712 | 4.02766 |
| continued | 3.37981 | 3.41326 | 3.80622 | 3.74698 |

## Components averaged within each domain

Savings relative to the frozen body. Positive is better. Native, byte, within, raw and pair-matched columns use millinats per token. Compact is millibits per suffix byte. Accuracy is the change in percentage points.

| Domain | Arm | Native | Byte | Within | Raw | Matched | Compact | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Web | exposure | -2.679 | -2.679 | +0.000 | -4.099 | -5.516 | -2.124 | +0.000 |
| Web | intercept | +1.148 | +1.148 | +0.000 | +1.661 | +6.478 | +0.897 | +0.026 |
| Web | group | +20.099 | +20.099 | +0.000 | +23.846 | +28.539 | +16.394 | +0.135 |
| Web | group+hist | +20.949 | +20.949 | -0.000 | +22.594 | +26.039 | +17.110 | +0.145 |
| Web | random | +14.526 | +8.152 | +6.373 | +16.563 | +22.319 | +11.839 | +0.134 |
| Web | random+hist | +14.578 | +8.132 | +6.446 | +15.037 | +18.180 | +11.977 | +0.134 |
| Web | token | +17.514 | +5.046 | +12.468 | +20.279 | +25.746 | +14.458 | +0.074 |
| Web | token+hist | +17.714 | +5.312 | +12.402 | +18.839 | +23.420 | +14.658 | +0.064 |
| Science | exposure | +28.443 | +28.443 | -0.000 | +28.237 | -6.228 | +12.576 | +0.011 |
| Science | intercept | +5.006 | +5.006 | -0.000 | +5.200 | +6.461 | +3.550 | +0.058 |
| Science | group | +9.656 | +9.656 | -0.000 | +10.284 | +30.094 | +8.695 | +0.076 |
| Science | group+hist | +29.268 | +29.268 | +0.000 | +29.713 | +25.501 | +18.003 | +0.102 |
| Science | random | +12.246 | +7.277 | +4.969 | +12.761 | +22.972 | +9.162 | +0.168 |
| Science | random+hist | +15.586 | +15.473 | +0.112 | +15.978 | +17.215 | +12.494 | +0.193 |
| Science | token | +20.930 | +1.449 | +19.481 | +21.442 | +26.939 | +15.568 | +0.096 |
| Science | token+hist | +27.143 | +15.869 | +11.274 | +27.583 | +22.913 | +17.995 | +0.087 |

## Geometry at the end of training

Averaged over fits. The projection column is the percentage of centered weight energy explained by first-byte membership. Effective rank uses the participation ratio of squared singular values. RMS is the centered logit change on a fixed training probe.

| Arm | Projection | Effective rank | Logit RMS |
|---|---:|---:|---:|
| intercept | 100.00% | 1.00 | 0.0879 |
| group | 100.00% | 3.36 | 0.4939 |
| group+hist | 100.00% | 2.88 | 0.5562 |
| random | 11.23% | 2.01 | 0.5544 |
| random+hist | 11.71% | 2.21 | 0.5849 |
| token | 21.03% | 1.09 | 1.0715 |
| token+hist | 27.60% | 1.21 | 1.1629 |

## Registered tests

Savings for group+hist vs each control in thousandths of the corresponding loss unit. Each interval uses 40,000 paired group resamples, adjusted for 64 tests and conditional on nine fits. Every start and the lower bound must be positive.

| Model | Domain | Control | Native | Compact |
|---|---|---|---:|---:|
| dot | Web | frozen | +21.32 [+19.25, +23.06] ✓ | +17.40 [+15.75, +18.91] ✓ |
| dot | Web | exposure | +23.96 [+21.85, +25.74] ✓ | +19.50 [+17.82, +21.04] ✓ |
| dot | Web | intercept | +20.18 [+18.29, +21.86] ✓ | +16.50 [+14.96, +18.00] ✓ |
| dot | Web | group | +0.88 [+0.54, +1.28] ✓ | +0.75 [+0.45, +1.06] ✓ |
| dot | Web | random | +6.45 [+4.47, +8.15] ✓ | +5.28 [+3.70, +6.68] ✓ |
| dot | Web | random+hist | +6.37 [+4.42, +8.04] ✓ | +5.12 [+3.56, +6.50] ✓ |
| dot | Web | token | +3.59 [+2.24, +5.16] ✓ | +2.78 [+1.53, +4.21] ✓ |
| dot | Web | token+hist | +3.49 [+2.20, +4.98] ✓ | +2.63 [+1.46, +4.00] ✓ |
| dot | Science | frozen | +29.23 [+27.51, +30.87] ✓ | +18.06 [+16.47, +19.48] ✓ |
| dot | Science | exposure | +1.15 [-0.95, +3.10] | +5.45 [+3.59, +7.21] ✓ |
| dot | Science | intercept | +24.59 [+23.07, +26.06] ✓ | +14.70 [+13.29, +16.00] ✓ |
| dot | Science | group | +19.88 [+18.98, +20.81] ✓ | +9.46 [+8.63, +10.29] ✓ |
| dot | Science | random | +16.84 [+15.55, +18.10] ✓ | +8.67 [+7.50, +9.81] ✓ |
| dot | Science | random+hist | +13.46 [+12.31, +14.57] ✓ | +5.33 [+4.28, +6.33] ✓ |
| dot | Science | token | +6.35 [+5.21, +7.59] | +2.13 [+1.06, +3.23] |
| dot | Science | token+hist | +0.67 [-0.44, +1.87] | -0.23 [-1.26, +0.81] |
| radial | Web | frozen | +20.58 [+18.44, +22.43] ✓ | +16.82 [+15.09, +18.36] ✓ |
| radial | Web | exposure | +23.29 [+21.09, +25.18] ✓ | +18.97 [+17.21, +20.53] ✓ |
| radial | Web | intercept | +19.42 [+17.45, +21.23] ✓ | +15.93 [+14.33, +17.50] ✓ |
| radial | Web | group | +0.82 [+0.48, +1.22] ✓ | +0.69 [+0.39, +1.00] ✓ |
| radial | Web | random | +6.40 [+4.33, +8.14] ✓ | +5.26 [+3.64, +6.71] ✓ |
| radial | Web | random+hist | +6.37 [+4.31, +8.06] ✓ | +5.15 [+3.56, +6.55] ✓ |
| radial | Web | token | +3.28 [+1.93, +4.78] ✓ | +2.53 [+1.32, +3.92] ✓ |
| radial | Web | token+hist | +2.97 [+1.68, +4.45] ✓ | +2.27 [+1.08, +3.62] ✓ |
| radial | Science | frozen | +29.30 [+27.59, +30.93] ✓ | +17.95 [+16.36, +19.36] ✓ |
| radial | Science | exposure | +0.50 [-1.59, +2.51] | +5.40 [+3.50, +7.16] |
| radial | Science | intercept | +23.93 [+22.43, +25.40] ✓ | +14.21 [+12.79, +15.51] ✓ |
| radial | Science | group | +19.34 [+18.45, +20.24] ✓ | +9.15 [+8.33, +9.96] ✓ |
| radial | Science | random | +17.20 [+15.89, +18.50] ✓ | +9.02 [+7.84, +10.17] ✓ |
| radial | Science | random+hist | +13.90 [+12.73, +15.05] ✓ | +5.69 [+4.62, +6.71] |
| radial | Science | token | +10.32 [+9.13, +11.57] | +2.74 [+1.63, +3.83] |
| radial | Science | token+hist | +3.58 [+2.48, +4.76] | +0.25 [-0.80, +1.31] |

52 of 64 passed. All 64 were required.

## Interpretation

The candidate cleared 32 of 32 checks on Web and 20 of 32 on science. It improved the frozen decoder on every panel. The comparison against the token head with the same extra objective on compact science was unresolved for both attention variants. The full decoder trained for the remaining steps scored substantially better than any adapter. This is a localization experiment, not a pretraining win.

The token head without the auxiliary objective placed 21.03% of its centered weight energy in the first-byte subspace. This rose to 27.60% with histogram supervision. The uniform permutation expectation is 12.47%. That expectation does not account for frequency or prove that this component drives better predictions. Real group offsets necessarily project to 100%.

## Reproduction

Use NumPy and Matplotlib and run `python plot.py` to rebuild the chart and tables. The training and analysis scripts record the implementation and require the original private training tapes, histogram, matching weights and prior checkpoint receipts. The [earlier comparison](../output-correction/README.md) defines the previous-token exposure rule. The compact suffix uses the [paired spacing edit](../text-conventions/spacing/README.md). No raw article text is included.

Arm labels use group for real first-byte membership, random for the shuffled partition, token for full vocabulary offsets and +hist for the auxiliary loss. Exposure is a frozen probability correction. Pair matching retains approximately half the mass. Each temperature was fitted on the ordinary decoder using separate calibration groups at step 128.
