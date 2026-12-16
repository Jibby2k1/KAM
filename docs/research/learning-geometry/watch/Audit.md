# Independent WISDM confirmation audit

All three primary and both secondary comparisons passed. For each of the five references, the combined predictor gave lower mean log loss in **all 135 wearer-by-start comparisons**. These comparisons involve the same 45 people across three fits. The uncertainty calculation resamples people, with the three fits and two calibration wearers held fixed.

| Reference | Millinats saved per prediction | Adjusted interval |
|---|---:|---:|
| Selected counts | 72.57 | 69.13 to 76.24 |
| Globally calibrated frozen student | 58.25 | 50.62 to 66.67 |
| One-symbol table with one-symbol centering | 17.09 | 14.86 to 19.39 |
| Selected counts with depth-matched centering | 61.52 | 58.79 to 64.42 |
| Selected counts with uncentered scores | 40.12 | 35.88 to 44.36 |

Savings equal reference loss minus the combined predictor's loss, multiplied by 1,000. The combined predictor uses the selected four-symbol table and subtracts typical neural scores conditional on the latest symbol. The stricter overlap rule excluded no additional evaluation windows. Thus it yields the same result and supplies no independent replication.

## What was verified

An independent CPU calculation reconstructed histories directly from the sealed WISDM watch symbols, scored the eight fixed positions and replayed start 3511 from frozen weights. It used separate streams and causal attention, a different history index ordering, a complete calibration-only count search, independently computed suffix means and slope fits, and an L-BFGS fit for global calibration. The 8,192 calibration predictions selected depth four and smoothing weight 128. The 45 evaluation wearers supplied 182,208 predictions. All 270 wearer-by-method loss means agreed within 0.000000015 nats. Maximum slope error stayed below 0.000000012. All top-one counts agreed.

A second calculation checked coverage, all six summaries, sign conventions, start-wise means, paired wearer percentile intervals and decision thresholds against the 135 wearer records. It used frequency weights for 50,000 bootstrap resamples and direct interpolation, with the three primary and two secondary comparisons adjusted separately. Only the first start had an independent CPU replay. This test concerns a fitted readout on one new sensor dataset.
