# What does shuffling byte labels teach?

On 2,304 previously examined windows per source after separate calibration, rolled byte labels saved 0.0203 nats per token on scientific text and cost 0.0055 on Web. A fixed training histogram at intact token boundaries saved 0.0343 on science and cost 0.0025 on Web. Dot and radial both showed the tradeoff. The proposed cut-prefix correction failed the Web safety and intact-context comparisons.


[Design](PLAN.md) · [Mathematical scope](MATH.md) · [Seed scores](scores.json)

![Loss saved](calibration.png)

Each cell gives raw then calibrated savings in millinats per native token against the ordinary baseline under the same calibration procedure. Positive is better. Equal averages over the two architectures, nine starts and two encodings. Calibration uses 192 groups per panel. Scoring uses 576 separate groups of four windows. All panels were previously opened.

| Training | FineWeb | C4 | arXiv | PubMed |
|---|---:|---:|---:|---:|
| Rolled labels | -7.31 / -5.90 | -6.48 / -5.15 | +23.11 / +19.99 | +23.04 / +20.68 |
| Fit histogram | -3.83 / -2.31 | -2.93 / -1.50 | +26.01 / +22.83 | +25.82 / +23.43 |
| Independent labels | -7.47 / -5.82 | -6.65 / -5.10 | +24.29 / +20.97 | +22.59 / +20.13 |
| Uniform bytes | -19.65 / -15.76 | -13.47 / -9.49 | +36.15 / +31.33 | -2.03 / -5.16 |
| Intact histogram | -4.06 / -2.77 | -3.36 / -2.16 | +37.23 / +33.90 | +37.24 / +34.75 |
| Intact roll | -6.77 / -5.66 | -6.27 / -5.25 | +33.86 / +30.71 | +34.67 / +32.27 |
| Uniform tokens | -18.96 / -13.91 | -15.35 / -10.38 | -2.56 / -7.38 | -14.98 / -18.17 |

## Registered contrasts

Paired intervals use 20,000 draws resampling groups within panels, with Bonferroni adjustment for 20 intervals. The fits and calibration groups are fixed. Positive costs mean worse performance. Equivalence requires the full interval inside ±3 millinats.

| Contrast | Dot | Radial |
|---|---:|---:|
| roll raw | +22.86 [+21.75, +24.05] ✓ | +23.28 [+22.12, +24.50] ✓ |
| roll calibrated | +20.16 [+19.21, +21.15] ✓ | +20.51 [+19.53, +21.53] ✓ |
| hist calibrated | +22.76 [+21.83, +23.72] ✓ | +23.50 [+22.56, +24.51] ✓ |
| hist vs roll | +2.60 [+2.46, +2.73] ✓ | +3.00 [+2.87, +3.12] |
| hist vs IID | +2.35 [+2.25, +2.46] ✓ | +2.80 [+2.71, +2.89] ✓ |
| hist vs uniform byte | +9.85 [+5.82, +12.99] ✓ | +10.24 [+6.18, +13.42] ✓ |
| hist vs intact hist | -10.95 [-11.32, -10.59] | -11.44 [-11.82, -11.08] |
| hist vs uniform token | +35.40 [+32.95, +37.47] ✓ | +36.41 [+33.92, +38.50] ✓ |
| FineWeb cost | +2.35 [+1.99, +2.70] | +2.27 [+1.91, +2.62] |
| C4 cost | +1.47 [+0.37, +2.14] | +1.53 [+0.46, +2.17] |

## Ordinary training trajectory

For hypothetical independent byte labels at 128 fixed fit contexts, averaged across starts and architectures. The variance fraction divides mean covariance trace by mean total squared logit gradient.

| Updates | Squared mean gradient | Trace | Variance fraction |
|---|---:|---:|---:|
| 0 | 0.00099 | 0.04777 | 98.0% |
| 128 | 0.12221 | 0.35041 | 74.1% |
| 512 | 0.14623 | 0.40086 | 73.3% |

## Interpretation

Only auxiliary labels were changed. Native next-token training always kept the true targets. The roll pairs each prefix with the previous row’s byte, wrapping within the batch. Independent labels draw from the same fit histogram with replacement. The fixed histogram instead gives each prefix every possible byte weighted by its training frequency. Intact uses whole original tokens through the last complete token ending by the cutoff. A cut prefix re-encodes the observed bytes in isolation. These can differ in length and content as well as tokenization. Intact is a training exposure control, not an inference procedure.

The histogram on intact tokens attained the largest average science saving among the eight arms. Its Web cost persisted. Fixed targets show that random label sampling was unnecessary for a science improvement on these panels. They do not establish exact equivalence. The radial interval against rolled labels exceeded the upper equivalence margin in the direction favoring the histogram. No general pretraining benefit or radial advantage follows.

A simple calibration explanation falls short. Scalar rescaling reduced the average rolled-label gain on scientific text from 23.08 to 20.34 millinats. The corresponding top-token accuracy improvements were only 0.043 and 0.053 percentage points on arXiv and PubMed. Calibration cannot change those rankings. The sources differ even within science. Uniform byte targets improved arXiv but hurt PubMed.

## How to reproduce the summaries

The [first comparison](FIRST.md) used 3,072 windows per panel for its development analysis. It includes [an orthogonality identity](MECHANISM.md). The follow-up reserves one quarter of these groups for calibration, so the two reports have different denominators. All 108 ordinary and rolled checkpoint hashes matched at steps 0, 128 and 512. Both experiments used small 635,742-parameter two-block models and one pass through 16,384 FineWeb windows. Radial changes dot attention by a key-norm bias. These experiments cannot establish the behavior of full KAM or large language models.

Run `python report.py` with NumPy and Matplotlib to regenerate the table and figure from aggregate scores. The scores file contains seed-level native NLL, calibrated NLL and accuracy in that order, plus fitted inverse temperatures, gradient moments and paired intervals. The training code records the experimental implementation. Rerunning training and resampling requires the original private input tapes and grouped receipts. No raw article text is included. Lean files use Lean and Mathlib 4.23.0.
