# Text conventions and the science advantage

[Frozen design](PLAN.md) · [Results by seed](results.json) · [Matching theorem](Overlap.lean) · [Audit](Overlap.audit)

![Text intervention](conventions.png)

Positive values favor intact histogram training over ordinary. A millibit per byte is one thousandth of a bit saved per scored byte under the chosen tokenization. Each intervention uses the same number of suffix bytes. Native calibration stays fixed throughout. Each cell gives raw / calibrated savings. The models score 2,304 opened windows per source, in groups of four. The edited sequences fit without clipping.

| Edit | FineWeb | C4 | arXiv | PubMed |
|---|---:|---:|---:|---:|
| Original | -2.86 / -2.00 | -2.43 / -1.59 | +30.64 / +27.89 | +29.86 / +27.76 |
| Lowercase | -1.10 / -0.72 | -0.17 / +0.10 | +30.64 / +27.89 | +29.86 / +27.76 |
| Punctuation → period | +0.56 / +0.92 | +0.58 / +0.96 | +40.98 / +36.44 | +30.73 / +27.65 |
| Both edits | +2.57 / +2.36 | +3.04 / +2.77 | +40.98 / +36.44 | +30.73 / +27.65 |
| Digits → zero | -2.15 / -1.44 | -1.69 / -1.03 | +31.46 / +28.45 | +31.66 / +29.00 |
| Rotate punctuation | +1.51 / +1.80 | +1.61 / +1.86 | +34.25 / +30.50 | +29.70 / +27.43 |
| Lowercase history | -2.85 / -2.08 | -2.39 / -1.66 | +30.64 / +27.89 | +29.86 / +27.76 |
| Lowercase suffix | -0.98 / -0.58 | -0.07 / +0.22 | +30.64 / +27.89 | +29.86 / +27.76 |
| Punct. history | -2.69 / -2.00 | -2.29 / -1.61 | +30.05 / +26.76 | +29.37 / +26.78 |
| Punct. suffix | +0.52 / +1.06 | +0.58 / +1.13 | +42.22 / +38.06 | +31.50 / +28.86 |

## Registered comparisons

Equal source weights within domain. Calibrated changes in millibits per byte. Intervals use 20,000 paired group resamples and adjust for twelve tests. A check requires an interval away from zero and all nine starts in that direction. Fits and temperature estimates are fixed.

| Comparison | Dot | Radial |
|---|---:|---:|
| Web lower − original | +1.533 [+1.389, +1.692] ✓ | +1.434 [+1.288, +1.594] ✓ |
| Web history lower − original | -0.082 [-0.110, -0.054] | -0.070 [-0.095, -0.045] |
| Web lower level | -0.232 [-0.540, +0.196] | -0.388 [-0.692, +0.032] |
| Science punctuation − original | +4.305 [+3.834, +4.802] ✓ | +4.135 [+3.681, +4.614] ✓ |
| Science history punctuation − original | -1.187 [-1.274, -1.103] ✓ | -0.919 [-1.003, -0.840] ✓ |
| Science punctuation − rotation | +3.086 [+2.682, +3.514] ✓ | +3.076 [+2.675, +3.495] ✓ |

## Same identities, different sources

For each encoding and source pairing, let c be the smaller of the two empirical frequencies of each token or pair. The largest possible mass shared by the two distributions is the sum m of c. This is one minus total variation distance. We evaluate both distributions of model savings at the same weights c/m. The part of the original contrast coming from that overlap equals m times the matched contrast. The remaining mass can have a very different effect. The [four proofs](Overlap.lean) justify this arithmetic. Matching is descriptive and does not isolate a causal effect.

These are calibrated whole-window savings in millinats per token, a different endpoint from the suffix intervention. The last column measures the fraction of the raw science minus Web difference contributed by the shared mass.

| Model | Match | Mass | Original Web | Original science | Matched Web | Matched science | Shared contribution |
|---|---|---:|---:|---:|---:|---:|---:|
| dot | Token | 82.6% | -2.41 | +33.71 | -0.08 | +40.36 | 92.5% |
| dot | Pair | 60.2% | -2.41 | +33.71 | +0.64 | +6.74 | 10.1% |
| radial | Token | 82.6% | -2.52 | +34.95 | -0.33 | +41.74 | 92.8% |
| radial | Pair | 60.2% | -2.52 | +34.95 | +0.40 | +7.08 | 10.7% |

## Source and boundary audit

[Original article checks](provenance.log) confirmed all 6,144 science windows occur verbatim in the corresponding archived text. The 1,536 selected source records had no uppercase ASCII. This is a property of these source files, not a claim about science writing.

[Post hoc boundary accounting](edges.log) groups original native predictions by the last byte of the previous token and the first byte of the target. Matrix order is ASCII space, punctuation, letter, digit, other. Space followed by punctuation accounts for 19.05 of 36.79 millinats of the science minus Web contrast, or 51.8%. This is an additive attribution, not the effect of a causal intervention. The transition occurs at 4.36–5.16% of science targets and 0.25–0.29% of Web targets. [Initial byte contributions](bytes.log) single out commas and periods.

All 108 checkpoint hashes matched. The lowercased Web mean did not clear zero in either architecture. Replacing punctuation throughout improved the relative science score on average, driven by arXiv. Editing only the history instead reduced the gain. Comparisons use the original source-specific temperatures throughout.
