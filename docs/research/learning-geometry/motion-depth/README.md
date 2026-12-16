# How much history should a local correction use?

A longer [table of transition counts](../motion-counts/README.md) sets a much stronger baseline for nine-symbol forecasts. Does a frozen network still add information? We used the same three dot students on five previously examined sensors. Each student processes two views of the same nine-symbol history and averages the scores. The network weights stayed fixed.

## The planned comparison

Select the count history depth d and smoothing on calibration participants. Then subtract the average neural score for the same d symbols from the score for this history. Back off to the longest suffix observed in calibration, ultimately the global mean. Add the scaled difference to the log count probabilities. Choose the scalar in [0,4] by leaving one calibration participant out at a time, using the same folds as count selection. The held participants enter neither fit. This reuse of folds does not provide a second independent validation.

Require at least five millinats per prediction saved on average over the reference, positive savings in all three starts and positive lower bounds from 50,000 paired wearer draws. Adjust the 95% intervals across five sources separately for each reference. The two references are selected counts alone and the [earlier neural correction](../local-transition/README.md) using one symbol for both counting and centering.

| Source | Depth | Saved vs counts | Saved vs earlier correction | Both passed |
|---|---:|---:|---:|---|
| HAR70+ | 4 | +2.46 [−0.18, 4.84] | +108.78 [88.21, 132.62] | No |
| MotionSense | 2 | +22.81 [18.49, 27.40] | +13.76 [6.22, 21.73] | Yes |
| MHEALTH | 4 | +7.86 [5.06, 10.27] | −5.28 [−10.10, −0.41] | No |
| Daily and Sports | 2 | +25.15 [19.78, 31.45] | +30.95 [14.65, 44.62] | Yes |
| Original phone | 2 | +55.08 [44.53, 66.51] | −50.09 [−58.45, −41.97] | No |

## A control worth testing separately

Keep the longer count history but subtract the average score given **just the last symbol**. This leaves the network free to distinguish short patterns that end alike. The control was planned. Its use as the preferred predictor was exploratory. Lower perplexity is better.

| Source | People | Original calibrated network | Longer counts | Center at count depth | Center at one symbol |
|---|---:|---:|---:|---:|---:|
| HAR70+ | 16 | 8.25 | 6.46 | 6.45 | **6.29** |
| MotionSense | 22 | 8.84 | 8.52 | 8.33 | **8.13** |
| MHEALTH | 8 | 12.41 | 11.81 | 11.71 | **11.45** |
| Daily and Sports | 6 | 9.62 | 8.99 | 8.77 | **8.69** |
| Original phone | 6 | **7.38** | 8.65 | 8.19 | 7.76 |

With this control, all 58 wearer records improved over counts alone. All 52 external records improved over the globally calibrated network. All six original phone wearers lost against it. The result also held on HAR70+ after removing repeated symbol spans. This motivated a [separate watch confirmation](../watch/README.md).

[Metrics](metrics.csv) · [Planned comparisons](tests.csv) · [Exploratory comparisons](one.csv) · [Independent verification](Audit.md). CSV losses are nats, signed as reference minus candidate. The main candidate is “deep” and the exploratory candidate is “one”. “Prior” always uses a one-symbol table. Depth and alpha columns describe each panel’s selected table. “Pool” averages scores within matched evaluation strata and serves only as a diagnostic.
