# Independent depth-centering audit

Positive savings mean the comparator's average negative log likelihood minus that of the depth-centered forecast. CSV units are nats per prediction. Multiply by 1,000 to obtain millinats.

| Source | Counts minus depth-centered | Earlier one-symbol estimator minus depth-centered | Longer counts with one-symbol centering minus depth-centered |
|---|---:|---:|---:|
| HAR70+ | +2.46 | +108.78 | −24.25 |
| MotionSense | +22.81 | +13.76 | −24.14 |
| MHEALTH | +7.86 | −5.28 | −23.17 |
| Sports | +25.15 | +30.95 | −9.43 |
| Phone | +55.08 | −50.09 | −53.79 |

Only MotionSense and Sports cleared both registered comparisons. Holding the longer count table fixed, one-symbol centering had lower loss than depth-matched centering on all five sources. That comparison was descriptive on already opened sources. The earlier one-symbol estimator uses a different count table. These comparisons have different meanings.

All 222 count results matched the prior selected tables. The independent calculation reconstructed 36 summaries and 30 paired contrasts, including the stricter HAR70+ view, using participant-frequency bootstrap weights. Results and decisions agreed. This verifies the sign, scale and averaging procedure conditional on the original calibration choices and fits.

For MotionSense at seed 3511 the independent CPU replay used the frozen student weights and raw prepared windows. It directly computed all eight history slices, separate streams, the selected two-symbol table with pseudocount 32, one-symbol table with add-half smoothing, residual centering with suffix fallback, calibration folds, scale fits and matched geometric pools. All 135,168 held predictions contributed to 132 participant summaries over six forecasts. Maximum errors were below 0.000000007 nats in mean loss and 0.00000001 in scale. Top-one counts and coverage matched exactly. The pooled forecast shares observations within evaluation strata and is a diagnostic only. This audit did not refit any neural weights.
