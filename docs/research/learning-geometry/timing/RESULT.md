# Recent relative errors showed a possible shock benefit

The direct reader did better on average when it could tell which forecaster had recently missed by more than usual. The improvement was consistent across seeds but uncertain across quarters. Neither reporting gaps nor older profiles clearly improved loss by themselves. **The prespecified test did not establish timely reliability.**

## What changed

The opened state and local government spending panel supplied 449 eligible shock pairs across 21 quarters and 37 IDs, plus 1,273 ordinary pairs across 28 quarters and 43 IDs. Both respondents needed two or more audits in q−14 through q−7 and at least one common audit date in q−6 through q−3. Audits use errors against third estimates. Removing every outcome after q−3 reproduced all eligible histories. Individual response publication times remain unverified.

Blank inputs give both sources identical zero sequences. Mask adds only the twelve observation flags. Profile also repeats each source’s older means of signed initial and updated errors, absolute updated error and improvement in absolute error at observed slots. This estimates stable traits over eight quarters. It cannot capture every persistent difference. Sources with fewer than two older audits receive zero profile values.

On each jointly observed recent date define d as absolute updated error minus that forecaster’s older mean. Shared adds the two forecasters’ average d to each older absolute-error mean. Own adds each forecaster’s own d instead. Other profile coordinates, masks and current forecasts stay fixed. For ineligible pairs both revert to profile. Separate fits can still differ on those pairs. Full restores the original time series of all channels.

![Estimated direct loss reductions and paired intervals](timing.svg)

## The primary comparison

Positive values favor retaining correctly assigned recent error information. Units are nats per pair. Brackets give paired 95% four-quarter block intervals.

| Direct comparison | Eligible shocks | Eligible ordinary |
|---|---:|---:|
| Relative error over shared error | +.00841 [−.00215, .01917] | +.00011 [−.00334, .00341] |
| Correct assignment over swapped deviations, frozen weights | +.01563 [−.00603, .03704] | +.00672 [−.00195, .01590] |
| Own over older profile | +.00507 [−.00129, .00993] | .00000 [−.00404, .00415] |
| Original full model over raw record swap | +.00916 [−.00666, .02611] | −.00475 [−.01934, .01065] |

The first three shock comparisons needed positive lower bounds. None cleared that threshold. Relative-error gains were .00739 to .00984 across five seeds and .00371 to .01707 when deleting one respondent at a time. Those checks share calendar shocks. They cannot replace date uncertainty.

The frozen swap preserves the sum of the two deviations and negates their difference. In particular, writing d₁ = c + r and d₂ = c − r, shared sets r to zero and swap replaces r by −r. If the forecast depends only on c, older profiles and masks, the swap must leave its logit unchanged. The observed mean absolute change was .197 logits across eligible shock pairs and seeds. This establishes sensitivity to relative errors. Sensitivity alone cannot prove useful prediction.

**Support limitation.** These are synthetic summary coordinates. A descriptive range check found at least one value outside the original absolute-error range [0,5] in 172 of 449 swapped shock pairs and 58 shared pairs. The shared reader was trained on that representation. The frozen swap can expose unfamiliar values. The secondary raw swap stays in range but also exchanges stable source characteristics. No post hoc clipping or selection was applied.

## Reporting patterns and older traits

| Direct reader | Shock loss | Shock gap, points | Ordinary loss | Ordinary gap, points |
|---|---:|---:|---:|---:|
| Blank | .53319 | +8.69 | .73133 | +11.79 |
| Mask | .53087 | +6.99 | .72625 | +10.62 |
| Profile | .53518 | +8.56 | .72729 | +10.65 |
| Shared | .53851 | +8.24 | .72740 | +10.79 |
| Own | .53011 | +7.77 | .72729 | +11.03 |
| Full | .51069 | +5.42 | .73953 | +11.04 |

Gap is confidence minus accuracy. Mask saved .00232 [−.00600, .01102] on shocks. Adding older profiles saved −.00430 [−.02124, .01018]. Full saved .01942 [−.00350, .04379] over own on shocks. It adds timing, signed errors and unmatched observations together. The ordinary gate minus direct gap was .00323 with own versus .03671 with full. The restricted summaries do not reproduce the original point gap, and the remaining channels are not separately identified.

## Secondary findings and decision

The gated reader gained .00972 [.00104, .01886] over shared on eligible shocks, but its frozen swap interval crossed zero. Across all 716 shocks the direct refit gained .00610 [.00045, .01228] while the swap gained .01054 [−.00112, .02302]. Across all 1,722 eligible pairs the direct swap gained .01200 [.00299, .02061] while the refit gained .00367 [−.00050, .00833]. These descriptive comparisons do not override the primary test.

The study reused the opened panel, four respondent folds, five seeds, identical minibatches and 256 updates per fit. We averaged paired losses over seeds and pairs within date, then weighted dates equally. Intervals use 20,000 circular resamples of four consecutive observed quarters conditional on the fitted seeds. The full and blank benchmarks were replayed or taken from sealed prior runs. All 160 new fits passed checks. Independent date-level loss calculations reproduced the primary contrasts. Stop with evidence of model sensitivity and unresolved predictive value. No equivalence or prospective transfer claim.
