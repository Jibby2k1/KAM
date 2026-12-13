# The average correction hurt. Its input-dependent remainder helped.

A rank-eight adapter shifts scores for the next word piece. We estimated the average shift for each vocabulary entry over development inputs, separately for each fit. No test labels or evaluation averages entered this estimate. Removing that vector improved the blended prediction in all four comparisons against both the full adapter and bypass.

![Loss comparisons of the two components and controls](components.png)

## Savings in millinats per target

The table uses a common temperature, the same contextual count partner and the same fitted decoder. The first three columns compare with bypass. The final column isolates the effect of removing the average. Positive means lower loss.

|Panel and scorer|Mean only|Full|Remainder only|Remainder over full, adjusted interval|
|---|---:|---:|---:|---:|
|RFC dot|−5.67|1.76|5.83|4.07 [2.55, 5.14]|
|RFC radial|−5.68|1.73|5.80|4.08 [2.66, 5.18]|
|CORDIS dot|−4.45|0.68|3.59|2.91 [1.85, 3.92]|
|CORDIS radial|−4.49|0.73|3.67|2.95 [1.91, 3.99]|

The mean vector is a different shift for each token. Subtracting a single number from all token scores would leave softmax unchanged. We removed a learned preference shared across inputs. The full effect differs from the sum of component effects because normalization and mixing are nonlinear.

## Decision

The remainder performed better with real labels than with reassigned labels in the specified incremental comparison. The joint rule also required the original full correction to beat bypass. That comparison remained unresolved on CORDIS. Neither joint label-specific claim passed. Removing the mean is a candidate for follow-up. The result does not establish a radial advantage, improvement over a separately calibrated baseline or transfer to new sources.

The estimates use 1,024 previously examined works per panel, 150 targets per work, six starts and four batch orders. We resampled RFC donor pairs or CORDIS master calls. All 40 adjusted contrasts and independent replay cover the original prediction controls, 144 factors and 48 checkpoint digest pairs. Local checks could not recreate remote weights or raw logits. The 24 jobs used 4,357 aggregate L4 seconds.
