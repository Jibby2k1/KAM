# A separate phone test of local transition correction

The prediction rule was frozen before downloading the data. The only fitted components on this sensor were the input thresholds and the specified calibration procedures on two people. Across the other 22 people, the [centered score correction](../README.md) helped relative to both the original student and the local transition table for **every participant** after averaging starts.

| Predictor | Perplexity | Change in loss vs corrected, millinats per reading |
|---|---:|---:|
| Centered scores plus table | **8.45** | 0 |
| Probability mixture | 8.62 | +20.28 [15.92, 24.30] |
| Original calibrated student | 8.84 | +45.54 [34.76, 55.26] |
| Uncentered scores plus table | 8.93 | +55.72 [47.22, 64.20] |
| Local transition table | 9.28 | +94.02 [86.64, 101.30] |

Top-one accuracy moved from 22.09% to 22.46%, versus 21.83% for the table. Most of the improvement was in the probability assigned to outcomes. Assigning the histories to other predictions for the same participant, step and latest reading raised loss by 173.23 [161.80, 183.74] millinats.

The primary decision required an average saving of at least five millinats against each of the original student, table and reassigned histories, positive in each of three starts, positive simultaneous lower limits and positive means after the stricter overlap screen. It passed. The secondary test against the two simpler combinations also passed. These were adjusted separately using two-sided 95% paired participant bootstrap percentiles with Bonferroni correction, 50,000 draws, seed 1606, conditional on the fits and calibration. The matched joint radial model saved only 0.84 millinats after centering relative to joint dot, with one negative start. The improvement does not require a radial score.

## Data and audit

We used [MotionSense by Malekzadeh and colleagues](https://github.com/mmalekzadeh/motion-sense) and its B accelerometer archive, Git blob `7d36567d642d3284aab580ece106e72d62f4d00a`. The first phone accelerometer axis is read in trial order. No activity label or demographic feature enters the model. There are 24 participants and 360 files. Nonoverlapping 66-reading blocks stay inside trial files and have consecutive row indices. There are no independent device timestamps in this file format. We retained at most 768 evenly spaced blocks per participant, then removed later matches to a 32-reading span. Ninety-seven of 18,432 blocks were removed. The first two people supplied 1,439 calibration blocks. The remaining 16,896 blocks supplied 135,168 forecasts. No retained sequence matched the prior phone training screen. No additional held-out blocks were lost to the 32-symbol sensitivity check, so its agreement adds no independent evidence.

Compute 15 empirical quantile boundaries for changes in acceleration on calibration blocks only. Score positions 9, 16, 24, 32, 40, 48, 56 and 64 with nine visible symbols at the original positions. The 15 boundaries were distinct. A second CSV reader reproduced all retained blocks, boundaries and symbols. Official dataset metadata, controls and reproducible split rules can establish source separation. They cannot exclude every possible participant overlap across unrelated datasets.

[Aggregate forecasts](metrics.csv) · [Contrasts](tests.csv). Results for several other model variants are descriptive. The written comparisons use the same prespecified student throughout.
