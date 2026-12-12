# Where does the calibrated loss change come from?

[Protocol](PLAN.md) · [Metrics](results.json)

![Decomposition](components.png)

Calibrated loss savings in millinats per native target. Positive favors the intervention. The first four exposure cells sum to the total. Uppercase and punctuation are overlapping diagnostic slices of these cells. The final two columns split the total by first byte and remaining token choice. Equal averages over two encodings, nine paired starts and two architectures.

| Source | Arm | Frequent seen | Frequent new | Rare seen | Rare new | Uppercase | Punctuation | Total | Byte | Within |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FineWeb | Uniform | -16.719 | -0.712 | +0.221 | +1.447 | -0.719 | -0.490 | -15.764 | -14.030 | -1.734 |
| FineWeb | Intact histogram | -2.684 | -0.033 | -0.050 | +0.001 | -1.217 | -0.681 | -2.766 | -3.029 | +0.264 |
| C4 | Uniform | -15.764 | -0.360 | +0.751 | +5.886 | -0.201 | -0.671 | -9.487 | -8.173 | -1.314 |
| C4 | Intact histogram | -2.434 | -0.001 | +0.073 | +0.204 | -1.201 | -0.719 | -2.158 | -2.594 | +0.436 |
| arXiv | Uniform | +2.219 | -0.387 | +15.996 | +13.504 | +0.000 | +38.761 | +31.332 | +29.737 | +1.595 |
| arXiv | Intact histogram | +33.013 | +2.977 | -1.316 | -0.773 | +0.000 | +16.464 | +33.901 | +43.363 | -9.461 |
| PubMed | Uniform | -5.681 | -0.085 | -0.112 | +0.721 | +0.000 | +9.703 | -5.156 | -3.570 | -1.586 |
| PubMed | Intact histogram | +31.809 | +3.102 | -0.098 | -0.061 | +0.000 | +21.207 | +34.752 | +41.999 | -7.247 |

## Adjusted contrasts

Majority means twice the contribution minus the total. Each lower bound and every seed must be positive for a claim. Paired 20,000 whole-group draws conditional on the previous calibration fits and model initializations. Intervals adjusted across 12 contrasts.

| Architecture | Source | Total | Frequent seen majority | Byte majority |
|---|---|---:|---:|---:|
| dot | arXiv | 33.17 [31.66, 34.83] ✓ | 31.73 [30.37, 33.25] ✓ | 52.82 [48.60, 57.54] ✓ |
| dot | PubMed | 34.24 [32.74, 35.80] ✓ | 28.36 [27.11, 29.66] ✓ | 49.08 [45.80, 52.74] ✓ |
| radial | arXiv | 34.63 [33.04, 36.35] ✓ | 32.52 [31.07, 34.09] ✓ | 52.83 [48.76, 57.33] ✓ |
| radial | PubMed | 35.27 [33.72, 36.90] ✓ | 29.37 [28.07, 30.73] ✓ | 49.41 [46.09, 53.08] ✓ |

All 162 hashes replayed. Full loss on every group matches the prior calibrated evaluation. Exposure is defined by mixed training target counts and adjacent token pairs. We cannot infer full-context familiarity from a seen pair. We retained grouped statistics only, so token-identity matching is reported in the [subsequent replay](../conventions/README.md). All four development sources had been examined before.

## A possible preprocessing effect

The [case audit](case.log) reconstructs both encodings and counts windows, bytes, uppercase ASCII bytes and windows with uppercase ASCII. The two science panels contain no uppercase ASCII at all. Punctuation-starting targets contributed 16.46 of 33.90 millinats on arXiv and 21.21 of 34.75 on PubMed. These are descriptive contributions, not causal evidence for case or punctuation. The domain comparison also changes text conventions. [Identity overlap](overlap.log) supports a matched follow-up.
