# Does a frozen output correction replace training?

On 2,304 opened windows per source, the frozen exposure correction beat retraining by 13.93 millinats per token on arXiv and 9.55 on PubMed. Ordinary training led on Web. Reweighting all sources to shared adjacent-token frequencies reversed the science result. Retraining passed all 24 matched checks and 48 of 72 overall. The shared distribution retains about half the mass. Neither architecture established a consistent training advantage.

![Native and matched results](reversal.png)

The chart compares the refit with the exposure correction. The same fitted models and examples are used twice. First we count tokens as they occur. Then we assign each adjacent token pair its smallest relative frequency across the four sources, normalized to sum to one. This second question gives more weight to common sequences and removes pairs missing from any source. It changes the estimand. [Recombined forecasts](COMPOSITE.md) further separate changes in group mass and within-group predictions.

[Worked derivation](MATH.md) · [Previous-token control](BIGRAM.md) · [Spacing test](../text-conventions/spacing/README.md)

[Design](PLAN.md) · [Proof](Redistribution.lean) · [Axiom audit](Redistribution.audit) · [Aggregates](results.json)

![Loss by source](output.png)

## Native prediction

The first column for each source is the ordinary model. The fixed rule moves 1/41 of the first-byte distribution toward the training histogram. Exposure uses the previous token to set the weight. Permuted uses the same exposure rule after scrambling histogram identities. Refit is the model trained with the extra histogram loss. Average over dot and radial, nine starts and two encodings. Each source uses 2,304 previously examined windows for scoring, separate from the 768 used to set temperature. Each cell gives raw then calibrated loss in nats per token. Lower is better.

| Source | Updates | Ordinary | Fixed | Exposure | Permuted | Refit |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb | 128 | 3.77961 / 3.77541 | 3.78387 / 3.77792 | 3.78377 / 3.77809 | 3.79929 / 3.79471 | 3.78254 / 3.77692 |
| FineWeb | 512 | 3.38067 / 3.37981 | 3.38607 / 3.38416 | 3.38587 / 3.38410 | 3.40081 / 3.39977 | 3.38474 / 3.38257 |
| C4 | 128 | 3.78811 / 3.78355 | 3.79188 / 3.78564 | 3.79214 / 3.78622 | 3.80757 / 3.80262 | 3.79056 / 3.78451 |
| C4 | 512 | 3.41399 / 3.41326 | 3.41859 / 3.41694 | 3.41890 / 3.41740 | 3.43364 / 3.43271 | 3.41735 / 3.41541 |
| arXiv | 128 | 4.07921 / 4.07903 | 4.05555 / 4.05566 | 4.04831 / 4.04849 | 4.09945 / 4.09932 | 4.06437 / 4.06381 |
| arXiv | 512 | 3.81109 / 3.80622 | 3.76542 / 3.76735 | 3.75549 / 3.75838 | 3.82853 / 3.82479 | 3.77386 / 3.77232 |
| PubMed | 128 | 4.06031 / 4.06003 | 4.03760 / 4.03656 | 4.03474 / 4.03369 | 4.08032 / 4.07997 | 4.04516 / 4.04441 |
| PubMed | 512 | 3.75021 / 3.74698 | 3.70568 / 3.70691 | 3.70134 / 3.70268 | 3.77012 / 3.76715 | 3.71297 / 3.71223 |

## What the refit changes relative to exposure

Calibrated millinats saved per token, except the compact suffix in millibits per byte. Positive favors refitting. Accuracy and mean reciprocal rank changes in percentage points. The format subset is a space followed by ASCII punctuation. The letters subset contains frequent ASCII alphabetic token pieces. They need not be whole words. Matching uses the common distribution of adjacent token pairs across all four sources.

| Source | Updates | Native | Byte | Within | Matched | Compact | Letters | Format | Accuracy | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FineWeb | 128 | +1.168 | +0.814 | +0.354 | +6.534 | +0.968 | -2.905 | -24.284 | +0.001 | +0.003 |
| FineWeb | 512 | +1.531 | +1.267 | +0.264 | +8.380 | +1.301 | -1.537 | -14.988 | -0.003 | +0.001 |
| C4 | 128 | +1.711 | +1.245 | +0.465 | +6.519 | +1.493 | -2.812 | -30.697 | +0.016 | +0.011 |
| C4 | 512 | +1.988 | +1.552 | +0.436 | +8.445 | +1.663 | -1.420 | -25.076 | -0.005 | -0.001 |
| arXiv | 128 | -15.324 | -8.598 | -6.726 | +9.973 | -8.349 | -6.997 | -131.369 | +0.019 | +0.002 |
| arXiv | 512 | -13.932 | -4.470 | -9.461 | +17.158 | -8.263 | -6.509 | -130.085 | +0.013 | +0.002 |
| PubMed | 128 | -10.720 | -6.617 | -4.103 | +9.567 | -3.597 | -3.571 | -167.291 | +0.013 | +0.000 |
| PubMed | 512 | -9.548 | -2.301 | -7.247 | +15.984 | -3.408 | -4.183 | -162.103 | +0.014 | +0.012 |

## Primary checks

Final calibrated loss saved by the refit. Units as above. Intervals resample 576 groups per source, adjusted for 72 comparisons and conditional on the fits, calibrations and empirical matching weights. A check requires positive lower bound and all nine starts positive.

| Architecture | Source | Slice | vs ordinary | vs fixed | vs exposure |
|---|---|---|---:|---:|---:|
| dot | FineWeb | Native | -2.73 [-3.07, -2.39] | +1.59 [+1.15, +2.00] ✓ | +1.53 [+1.17, +1.87] ✓ |
| dot | FineWeb | Matched pairs | +0.99 [+0.67, +1.36] ✓ | +9.88 [+9.65, +10.10] ✓ | +8.48 [+8.26, +8.69] ✓ |
| dot | FineWeb | Compact | -2.05 [-2.34, -1.74] | +1.30 [+0.90, +1.68] ✓ | +1.29 [+0.95, +1.60] ✓ |
| dot | C4 | Native | -2.08 [-2.74, -0.78] | +1.57 [+1.03, +2.06] ✓ | +2.03 [+1.31, +3.40] ✓ |
| dot | C4 | Matched pairs | +1.02 [+0.71, +1.33] ✓ | +9.96 [+9.72, +10.20] ✓ | +8.56 [+8.33, +8.78] ✓ |
| dot | C4 | Compact | -1.63 [-2.14, -0.69] | +1.28 [+0.79, +1.72] ✓ | +1.68 [+1.11, +2.70] ✓ |
| dot | arXiv | Native | +33.17 [+31.42, +35.14] ✓ | -5.71 [-7.48, -4.15] | -14.65 [-16.79, -12.73] |
| dot | arXiv | Matched pairs | +8.77 [+8.51, +9.04] ✓ | +18.42 [+18.14, +18.70] ✓ | +16.94 [+16.67, +17.22] ✓ |
| dot | arXiv | Compact | +13.51 [+12.01, +15.16] ✓ | -4.44 [-6.10, -2.92] | -8.94 [-10.90, -7.12] |
| dot | PubMed | Native | +34.24 [+32.46, +36.27] ✓ | -5.61 [-7.24, -4.18] | -9.71 [-11.41, -8.31] |
| dot | PubMed | Matched pairs | +7.90 [+7.65, +8.16] ✓ | +17.36 [+17.09, +17.65] ✓ | +15.89 [+15.63, +16.16] ✓ |
| dot | PubMed | Compact | +12.20 [+10.64, +13.92] ✓ | -3.28 [-4.82, -1.94] | -3.61 [-5.19, -2.27] |
| radial | FineWeb | Native | -2.80 [-3.13, -2.45] | +1.60 [+1.16, +2.00] ✓ | +1.53 [+1.17, +1.87] ✓ |
| radial | FineWeb | Matched pairs | +0.75 [+0.43, +1.11] ✓ | +9.69 [+9.47, +9.91] ✓ | +8.28 [+8.07, +8.49] ✓ |
| radial | FineWeb | Compact | -2.08 [-2.37, -1.76] | +1.32 [+0.92, +1.67] ✓ | +1.31 [+0.97, +1.61] ✓ |
| radial | C4 | Native | -2.24 [-2.89, -0.97] | +1.48 [+0.93, +1.99] ✓ | +1.94 [+1.24, +3.30] ✓ |
| radial | C4 | Matched pairs | +0.72 [+0.42, +1.02] ✓ | +9.72 [+9.49, +9.95] ✓ | +8.33 [+8.11, +8.53] ✓ |
| radial | C4 | Compact | -1.73 [-2.24, -0.82] | +1.24 [+0.75, +1.68] ✓ | +1.64 [+1.07, +2.63] ✓ |
| radial | arXiv | Native | +34.63 [+32.80, +36.66] ✓ | -4.21 [-5.78, -2.82] | -13.21 [-15.17, -11.46] |
| radial | arXiv | Matched pairs | +9.26 [+8.99, +9.51] ✓ | +18.86 [+18.59, +19.13] ✓ | +17.37 [+17.11, +17.64] ✓ |
| radial | arXiv | Compact | +14.34 [+12.77, +16.07] ✓ | -3.05 [-4.53, -1.70] | -7.58 [-9.39, -5.91] |
| radial | PubMed | Native | +35.27 [+33.43, +37.40] ✓ | -5.04 [-6.69, -3.59] | -9.39 [-11.05, -7.98] |
| radial | PubMed | Matched pairs | +8.14 [+7.90, +8.40] ✓ | +17.57 [+17.30, +17.83] ✓ | +16.08 [+15.83, +16.32] ✓ |
| radial | PubMed | Compact | +12.57 [+10.95, +14.36] ✓ | -2.71 [-4.25, -1.40] | -3.20 [-4.74, -1.92] |

48 of 72 passed. All 72 are required to claim a consistent training gain.

## Reproduction and limits

Use Python, NumPy and Matplotlib to run `python report.py` here. It rebuilds the core table and chart from the seed summaries. The training implementation uses the private tape layout, including prior calibrated reference receipts. The public files exclude raw text and per-window predictions. The models have 635,742 parameters and use dot attention or a radial variant with a key-norm bias. Both see 16,384 FineWeb training windows in one pass. All four sources were examined before this comparison. No transfer claim follows.

The empirical matching weights cover 51.05% and 48.70% of adjacent-token probability mass across all four panels, depending on encoding. This comparison uses observed target identities and is descriptive only. All frozen corrections use training statistics at prediction time. Temperature calibration uses a separate subset within each source. We also give raw results.
