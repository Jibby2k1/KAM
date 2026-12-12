# What does a space before punctuation change?

On 2,304 previously examined windows per source, the calibrated advantage of first-byte frequency training over ordinary training differed by 29.62 millibits per suffix byte between science and Web. Removing eligible spaces before commas and periods reduced that difference to 15.03, a 49.3% reduction. Neither architecture cleared the test for more than half. Both models scored worse on spaced text. The auxiliary model lost less. Editing only the history had little effect. This finding concerns formatting sensitivity in small dot and radial models.


[Protocol](PLAN.md) · [Scores](results.json) · [Data checks](tapes.log) · [Case and punctuation](../conventions/README.md) · [Where loss changed](../native/README.md)

![Effect of punctuation spacing](spacing.png)

## What the model saw

Two small language models read the same text. Both train on true next tokens. One also learns a fixed distribution of first bytes from the training set at intact boundaries. We measure the loss of the ordinary model minus the loss of that model. Positive means the auxiliary objective helped. Both dot and radial were tested with nine starts and two encodings. See the [training comparison](../../byte-regularization/README.md).

Take the example “a cat, a dog.” In compact text, the comma follows the word directly. In spaced text, the same phrase reads “a cat , a dog.” We edit only eligible commas and periods followed by a space. History edits hold all target tokens fixed. Suffix edits change both the targets and their teacher-forced context. The last control moves an existing space across the punctuation while preserving byte count. No edited window required clipping.

All panels are development material. Each has 576 groups of four windows scored after calibrating on separate groups. Rates measure the code length of the specified token sequence divided by suffix bytes. They are not marginal likelihoods over all segmentations. All 108 checkpoint hashes matched, as did every original calibrated group score.

## Savings per suffix byte

Millibits per byte. Each entry gives uncalibrated / calibrated / calibrated with original byte denominator. The last number checks how much the change in length affects the comparison.

| Edit | FineWeb | C4 | arXiv | PubMed |
|---|---:|---:|---:|---:|
| Original | -2.86 / -2.00 / -2.00 | -2.43 / -1.59 / -1.59 | +30.64 / +27.89 / +27.89 | +29.86 / +27.76 / +27.76 |
| Compact | -2.93 / -2.06 / -2.06 | -2.52 / -1.68 / -1.68 | +15.75 / +13.92 / +13.75 | +13.65 / +12.39 / +12.22 |
| Spaced | +12.45 / +13.60 / +13.78 | +12.99 / +14.07 / +14.25 | +31.05 / +28.28 / +28.29 | +30.10 / +28.00 / +28.01 |
| Compact history | -2.86 / -1.99 / -1.99 | -2.43 / -1.59 / -1.59 | +30.68 / +27.93 / +27.93 | +29.87 / +27.80 / +27.80 |
| Spaced history | -2.87 / -2.01 / -2.01 | -2.43 / -1.60 / -1.60 | +30.64 / +27.88 / +27.88 | +29.86 / +27.76 / +27.76 |
| Compact suffix | -2.93 / -2.06 / -2.06 | -2.52 / -1.69 / -1.69 | +15.71 / +13.88 / +13.70 | +13.63 / +12.35 / +12.18 |
| Spaced suffix | +12.44 / +13.61 / +13.79 | +12.99 / +14.08 / +14.27 | +31.06 / +28.28 / +28.29 | +30.10 / +28.00 / +28.01 |
| Compact commas | -2.90 / -2.03 / -2.03 | -2.47 / -1.63 / -1.63 | +21.93 / +19.79 / +19.66 | +19.31 / +17.77 / +17.62 |
| Spaced commas | +7.31 / +8.35 / +8.42 | +7.33 / +8.30 / +8.36 | +30.64 / +27.89 / +27.89 | +29.86 / +27.76 / +27.76 |
| Compact periods | -2.90 / -2.03 / -2.03 | -2.48 / -1.64 / -1.64 | +24.55 / +22.11 / +21.98 | +24.30 / +22.49 / +22.37 |
| Spaced periods | +2.37 / +3.35 / +3.37 | +3.34 / +4.28 / +4.30 | +31.05 / +28.28 / +28.29 | +30.10 / +28.00 / +28.01 |
| Move space after mark | -2.80 / -1.94 / -1.94 | -2.33 / -1.50 / -1.50 | +46.94 / +42.84 / +42.84 | +47.02 / +44.04 / +44.04 |

## Registered contrasts

Calibrated estimates with actual byte counts. Intervals use 20,000 paired group bootstrap draws conditional on the models and calibration, adjusted across 12 tests. A check requires an interval excluding zero and all seeds agreeing on direction. A positive fourth contrast means more than half the original gap disappeared under compact formatting.

| Comparison | Dot | Radial |
|---|---:|---:|
| Web spaced − compact | +15.48 [+14.88, +16.11] ✓ | +15.94 [+15.32, +16.59] ✓ |
| Science spaced − compact | +14.70 [+14.21, +15.21] ✓ | +15.26 [+14.75, +15.78] ✓ |
| Reduction in domain gap | +14.32 [+13.83, +14.81] ✓ | +14.86 [+14.35, +15.37] ✓ |
| Half of original gap − compact gap | -0.19 [-0.76, +0.38] | -0.25 [-0.83, +0.34] |
| Science suffix alone | +14.78 [+14.29, +15.28] ✓ | +15.27 [+14.77, +15.79] ✓ |
| Science history alone | -0.07 [-0.09, -0.05] | -0.01 [-0.02, +0.01] |

## How hard was each version?

Calibrated code lengths in bits per suffix byte. Each cell gives ordinary / histogram. A wider gap can arise because both models become worse and the ordinary model loses more. These scores describe the specified edited sequences. Their byte strings and token counts can differ.

| Source | Original | Compact | Spaced | Moved space |
|---|---:|---:|---:|---:|
| FineWeb | 2.66853 / 2.67053 | 2.66822 / 2.67028 | 2.76110 / 2.74750 | 2.66872 / 2.67065 |
| C4 | 2.76103 / 2.76262 | 2.76057 / 2.76225 | 2.85159 / 2.83753 | 2.76133 / 2.76283 |
| arXiv | 3.07954 / 3.05165 | 2.99493 / 2.98101 | 3.08199 / 3.05372 | 3.11480 / 3.07196 |
| PubMed | 2.96919 / 2.94143 | 2.87190 / 2.85951 | 2.97050 / 2.94250 | 3.00298 / 2.95894 |

Rebuild the summary and plot with Python, NumPy and Matplotlib by running `python report.py` in this directory. Full replay requires the private tapes, model inputs and grouped receipts. The public release includes only aggregate data.
