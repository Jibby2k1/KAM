# Does the reader actually use the entropy difference?

[Explore the forecast](https://www.raulv.dev/KAM/entropy.html) · [Diagnostic protocol](GAP_INTERVENTION_PROTOCOL.md) · [Results](GAP_INTERVENTION_RESULTS.json) · [Reversal proof](MirrorCost.lean) · [Audit](MirrorCost.audit)

We changed one input to a frozen reader. On APNIC, replacing the observed entropy difference with its training mean increased perplexity from **26.87 to 27.44**. Reflecting the signal about that mean pushed it to **29.15**. DataCite gave the same ordering. The reader benefits from getting the right signal on the right prefix.

![Alignment with earlier errors, the offsetting KL cost, and the actual gain over a constant, a reversal, and a permutation on three previously opened panels.](gap-intervention.png)

## Which prediction changed?

We used the nine-coefficient model from the [feature study](MEMBERSHIP_CONFIRM.md#what-does-a-single-number-explain). Eight coefficients calibrate the original log odds. The ninth multiplies the standardized difference between the native and learned entropies within memory. The token distributions inside and outside memory stay fixed. We varied only the standardized difference.

- **Fit mean** sets the feature to zero in standardized units. The spline is held fixed. Fitting a new spline without the feature is a separate comparison.
- **Reflected** changes the sign of the standardized difference, leaving its distance from the fit mean intact.
- **Permuted** assigns another host's or date's feature within a five-percentage-point bin of original hit probability. Labels play no role in donor selection. All APNIC inputs moved. Three DataCite inputs per seed and one to five web inputs stayed fixed in bins that could not be reassigned.

| Opened panel | Targets per seed | Actual perplexity | Fit mean | Reflected | Permuted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web, 64 hosts | 53,999 | 25.521 | 26.026 | 27.576 | 26.463 |
| APNIC, 44 dates | 68,510 | 26.869 | 27.439 | 29.149 | 27.903 |
| DataCite, 31 dates | 36,896 | 25.812 | 26.540 | 28.587 | 26.998 |

The observed input beat all three replacements in every seed and cleared every paired lower limit on both publishers. Against the fit mean the gains were **20.977 [17.624, 24.548]** and **27.843 [22.269, 34.542]** millinats per target on APNIC and DataCite. The intervals use 4,000 paired resamples of whole dates and condition on the three fitted models. The permutation intervals also condition on a single donor assignment per fit.

Restoring this input helped hits and misses separately on average against the fit mean. The [independent publisher test](MEMBERSHIP_CONFIRM.md) instead compares a fourteen-coefficient predictor with the earlier combined reader. That comparison lost ground on misses. Both the model and the baseline matter.

## Why reversal exaggerates the apparent value of a feature

Let $m$ be the probability of a hit at the fit mean, $n_+$ the observed forecast and $n_-$ its reflection. With no clipping, their log odds move by $+d$ and $-d$ from the center. For target indicator $h$ and binary log losses $L_0,L_+,L_-$, the [membership identity](ENTROPY_GAP.md) gives

$$
L_0-L_+ = (h-m)d - D(m\Vert n_+).
$$

Here $D$ is Bernoulli KL divergence. Reversing the feature changes the sign of the first term. Adding the two identities cancels the target.

$$
\underbrace{(L_- - L_+)}_{\text{gain over reflection}} -
2\underbrace{(L_0 - L_+)}_{\text{gain over the mean}}
=D(m\Vert n_+)+D(m\Vert n_-).
$$

The right side is positive for any nonzero symmetric move between interior forecasts, **regardless of the label**. A large reversal penalty alone can therefore be misleading. On DataCite, restoring the actual signal earned 51.555 millinats in alignment with the original errors and paid 23.712 in KL cost. That leaves 27.843. The gain over reflection was 102.131, including 46.444 millinats of excess over twice the mean comparison. Figures are independently rounded.

No residual in the three panels reached the clipping limit. For asymmetric realized log-odds changes $d_+,d_-$, the difference between the left and right sides is $(m-h)(d_++d_-)$. The absolute error in any weighted average is at most the corresponding average of $|d_++d_-|$. The [Lean result](MirrorCost.lean) proves the identity, strictness and this bound with nonnegative weights.

## Checks and scope

The original predictions reproduced the archived group scores to within $1.3\times10^{-14}$ nats per target. These are post hoc interventions on previously opened panels. They establish reliance on a calibrated feature in this predictor. They cannot establish unique information, unrestricted transfer or a pretraining improvement. The San Francisco Fed and SRON tests were excluded.

Run the two generated checks with NumPy and regenerate the chart with Matplotlib.

~~~sh
python3 odds_example/test_coalition.py
python3 odds_example/test_gap.py
python3 gap_plot.py GAP_INTERVENTION_RESULTS.json gap-intervention.png
~~~

[Assignment and intervention](odds_example/gap_core.py) · [Grouped estimates](odds_example/gap_reduce.py) · [Figure checks](gap_plot.py). To check the dependent Lean proof, build the [entropy module](EntropyGap.lean) as an importable module first. In a Lean 4.23.0 project with Mathlib v4.23.0, from the proof directory, run the following.

~~~sh
lake env lean -DwarningAsError=true -o EntropyGap.olean EntropyGap.lean
lake env sh -c 'LEAN_PATH=".:$LEAN_PATH" lean -DwarningAsError=true MirrorCost.lean'
~~~
