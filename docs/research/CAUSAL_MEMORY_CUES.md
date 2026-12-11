# Which visible cues improve the same count decoder?

A six-coefficient memory reader improves next-token perplexity from **20.2726 to 20.1591** on an archived host-disjoint development split. The strongest contribution comes from cases where count memory gives competing tokens tied support. The effect clears the prespecified controls and warrants independent source validation.

![Matched next-token gains and the predictive Fisher spectrum for the six cue weights](../demo/causal-visible-cues.png)

## The comparison

The short decoder, longer visible history, count mixture and available candidate tokens are fixed. All readers may change how the existing probability mass is divided among supported candidates. They share the same maximum log tilt. The six cue scores use count share, decoder probability, multiplicity, nearest lag, maximum suffix match depth and average lag weighted by occurrence mass. The temperature arm adjusts only count confidence. The rotated control uses six coefficients with cue vectors reassigned within each query. Carried dot and SiLU use the trained score changes replayed on the common count decoder.

For each paired seed, 768 fit hosts estimate coefficients and 128 separate fit hosts select regularization. The development split contains 68,241 tokens across 112 separate hosts. Reported loss averages over all targets. Paired 95% intervals resample development hosts with the three training seeds held fixed. All three HiPerGator tasks under array 55229323 completed on RTX 6000 GPUs.

| Reader | Perplexity | Gain over counts, millinats per target |
|---|---:|---:|
| Counts | 20.2726 | |
| Visible cues | 20.1591 | +5.615 [+5.056, +6.196] |
| Count temperature | 20.2400 | +1.609 [+1.402, +1.822] |
| Rotated cues | 20.2698 | +0.139 [−0.126, +0.414] |
| Carried dot | 20.2597 | +0.637 [+0.447, +0.828] |
| Carried SiLU | 20.2598 | +0.631 [+0.442, +0.816] |

Visible cues improve by **+4.006 [+3.601, +4.435]** over count temperature and **+5.476 [+4.902, +6.090]** over rotated cues. All three seed effects favor cues in all three registered contrasts. Tied candidates contribute +5.915 millinats per all targets. Broader eligible candidates contribute −0.300. One fit selects zero regularization and very large coefficients, which can saturate the bounded tilt. Raw coefficient magnitudes should therefore be interpreted with the selected penalties and the actual predictive changes. [Aggregate data and selected fits](CAUSAL_MEMORY_CUES_RESULTS.json)

## Why test the optimizer here?

The initial gradient estimated on one fit half closely agrees with the gradient from the other under the pooled predictive Fisher metric. Their cosine is 0.993–0.994. Rotating the associations gives cosines of 0.015–0.064. The Fisher spectrum spans a factor of 3,116–3,142 in the registered feature coordinates. A damped Fisher direction from one half, rescaled using the other half to predictive KL of 0.00001 nats, gains +0.562 to +0.611 millinats per target there. The pooled metric uses covariates from both fit halves. The measured step is a directional diagnostic within fit. An identical-objective optimizer comparison is still needed.

The predictive Fisher quadratic is zero exactly when the candidate parameter direction changes no visible predictive probability to first order on the positive support. Lean verifies this finite statement. A second Lean identity decomposes log-score gains through the true conditionals. In expectation the gain over the practical count baseline contains conditional information from the new cue, any calibration error of the original counts, and the remaining fitting error of the cue model. The experiment measures the overall gain, with a one-dimensional calibration control. [Predictive Fisher proof](VisibleFisher.lean) · [Log-score identity](ConditionalGain.lean)

The independent history experiment establishes that authentic longer count memory transfers. This visible-cue result concerns a later reader evaluated on the opened archive. [Independent count result](AUTHENTIC_LONG_MEMORY.md)

A later causal replay finds that most of this gain comes from changing mass between evidence classes. Tied target membership identifies where improvement occurs in the source. [Allocation intervention](CUE_ALLOCATION_AND_CONTINUATION.md)
