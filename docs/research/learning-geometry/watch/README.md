# What should a phone model carry over to a watch?

**The combined forecast improved log loss for all 45 test wearers at every one of three starts.** It beat each of five references. Perplexity fell from 11.17 with the calibrated phone model to 10.54. Top-one accuracy rose from 16.36% to 17.91%. The task predicts the next change in acceleration among 16 bins. It does not predict activity labels.

![The two history lengths and five paired improvements](watch.png)

## How the prediction works

Two calibration wearers supply local statistics. A table estimates what usually comes after the last four symbols. A frozen phone-trained network scores the history using nine symbols. Subtract the average neural score among calibration histories that share just the last symbol. This preserves differences among shorter motion patterns that end alike.

For a history h, write c for its latest symbol, s for its four-symbol suffix and z for the vector of neural scores. The forecast is

    p(y | h) ∝ b(y | s) exp{β [z_y(h) − μ_y(c)]}.

Here b is a smoothed count table and μ is a calibration mean. A systematic additive score shift depending only on c cancels for observed calibration groups, even when the table uses more history. The [centering proof](../local-transition/Center.lean) gives that algebra. It makes no performance guarantee.

Consider two possible outcomes with local odds 1 to 3. If the network favors the first outcome by 0.8 log-odds units more than it usually does after c, a scale of 0.4 adds 0.32 to the local log odds. This moves its probability from 25% to about 31.5%. This example illustrates the calculation.

## Frozen confirmation

The [earlier comparison](../motion-depth/README.md) had already examined five datasets. We chose one predictor before scoring this new [WISDM watch source](Source.md). We reserved the first two people for all local fitting. Four people sampled near 50 Hz had no qualifying windows under the fixed continuity rule. The remaining 45 provided 22,776 windows and 182,208 test predictions per start. All passed the overlap screen.

| Forecast | Perplexity ↓ | Accuracy ↑ | Millinats saved by proposed forecast [adjusted interval] |
|---|---:|---:|---:|
| Four-symbol counts, center on one symbol | **10.54** | **17.91%** | Reference |
| Selected counts alone | 11.33 | 16.86% | 72.57 [69.13, 76.24] |
| Globally calibrated student | 11.17 | 16.36% | 58.25 [50.62, 66.67] |
| One-symbol counts, center on one | 10.72 | 17.26% | 17.09 [14.86, 19.39] |
| Four-symbol counts, center on four | 11.20 | 16.87% | 61.52 [58.79, 64.42] |
| Four-symbol counts, no centering | 10.97 | 17.41% | 40.12 [35.88, 44.36] |

Each frozen [split dot student](../student/README.md) used update 128. The same eight positions per window and nine visible symbols applied throughout. As in the [count comparison](../motion-counts/README.md), leaving one calibration wearer out at a time selected depth four and smoothing weight 128. Each combination fit its own scalar in [0,4] using the same folds, then refit the tables and means on both wearers. The proposed scalar averaged 0.399. The globally calibrated student fit a common scale and outcome offsets. No evaluation participant influenced fitting.

We required at least 0.005 nats of mean saving per target, a positive effect at every start, a positive adjusted lower bound and a positive mean on the strict screen. All three primary comparisons and both secondary comparisons passed. We averaged within wearer, then equally across wearers and starts. Perplexity exponentiates mean loss. The 95% percentile intervals used 50,000 paired wearer resamples with seed 2006 and Bonferroni adjustment separately for the three primary and two secondary comparisons. They condition on training starts and calibration data. Three fits on 45 people do not give 135 independent people.

## Which scores helped?

This follow-up used the opened watch results. Fix the scale and write the correction as a sum. For an unobserved suffix, use the longest observed shorter suffix, falling back to the global score mean.

    A = μ(s) − μ(c)      difference between short patterns
    B = z(h) − μ(s)      remaining difference within a pattern
    A + B = z(h) − μ(c)

![The two orders of adding short-pattern and remaining scores](allocation.png)

Adding A alone saved 46.35 millinats over counts. Adding B alone saved only 2.61. Adding B after A saved 26.22. The gain from one piece depends on which other piece is present. Averaging both orders allocates 58.16 of 72.57 millinats (80.1%) to A. Changing the common scale to the value fitted for B alone still allocated more to A, 43.17 of 57.69 millinats. This convention shares the interaction equally. The allocation is descriptive. B can include position, shifts between people and errors in estimating the averages. It cannot isolate long-range reasoning.

The same correction lost against the calibrated network on every one of the six original phone participants. It requires target-domain calibration. This supports a readout improvement for frozen dot models on a new sensor sample. It leaves superiority of a KAM architecture and improvement in language pretraining unproven.

[NumPy implementation](hybrid.py) · [Direct checks](check.py) · [Scores](metrics.csv) · [Comparisons](tests.csv) · [Decomposition](parts.csv) · [Independent CPU audit](Audit.md). CSV losses use nats. “One” denotes the proposed combination, “deep” centers at the count depth and “prior” uses one-symbol counts. In the decomposition, “deep” names the scale fitted for B alone.
