# Reserving the adaptive cap for shock revisions

A high cutoff selected on development preserved ordinary-revision performance. It capped fewer than half of the held shock pairs and missed the preservation criterion against always-adaptive on the shock slice. [Training and reliability figure](../../../docs/demo/media/shock-only-cap-calibration.png)

## How the cutoff was chosen

The target is the third BEA estimate of real nonresidential fixed investment growth. Predict which of two forecasters’ revised quotes is closer. The holdout uses later quarters and respondent IDs kept out of each fold’s fit. These are new outcome values from the same survey and economic calendar as the prior cap studies, with some shared anonymous IDs and macroeconomic shocks. Archived individual responses are used retrospectively. Their historical public availability remains unverified. [Individual forecasts](https://www.philadelphiafed.org/surveys-and-data/rnresin) · [Official releases](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rinvbf)

Every arm starts from identical random weights within a seed and fold, has 1,182 parameters, sees the same past volatility, disagreement and audit features, and trains on 24,576 sampled pairs. Train four controls and four shock-only candidates across five paired seeds and four folds. Control arms are the adaptive cap on every example, the one-point fixed cap, the uncapped signed gate, and the direct GRU. Each shock-only candidate uses the same adaptive cap when the larger absolute revision meets its candidate cutoff, and bypasses clipping below it. The cutoff grid comes from the 60th, 75th, 85th, and 95th percentiles of the quarter-weighted training distribution. The **95th percentile** won on 2013–2017 development quarters, at **0.74481** log loss. The alternatives scored 0.74640, 0.75630, and 0.74890, respectively. The resulting cutoff is **13.12–14.11 annualized growth points** across folds. The seal precedes held scoring and locks the selected candidate and all fitted checkpoints. [Protocol](PROTOCOL.md) · [Development seal](selection.json) · [Source and cutoff receipt](source-receipt.json)

For scoring, the same independent 80th-percentile training rule as the preceding adaptive study defines the shock slice in all arms. That lower threshold is **7.60–7.84 points** on this target. The selected gate applies the cap on **171 of 397 shock pairs** (43% raw, 24% with equal quarter weight) and **zero of 2,036 ordinary pairs**. The pooled held result uses **2,433 pairs, 28 quarters, and 56 IDs**. Report log loss in nats per pair with equal weight per observed quarter.

## Held results at update 256

| Model | Shock log loss | Ordinary log loss | All log loss |
| --- | ---: | ---: | ---: |
| Shock-only gate | 0.60741 | 0.69004 | 0.67104 |
| Always-adaptive cap | 0.57737 | 0.68928 | 0.66819 |
| Fixed cap | **0.57688** | **0.68763** | **0.66744** |
| Uncapped signed | 0.70872 | 0.69077 | 0.71372 |
| Matched GRU | 0.58240 | 0.71580 | 0.69131 |

Against the uncapped gate on ordinary pairs, the shock-only gate gains **0.00073 [−0.00522, +0.00698]**, passing the prespecified requirement that the lower paired interval exceed −0.01 nats. Against always-adaptive on the shock slice, the gain is **−0.03003 [−0.16824, +0.07916]**, missing that requirement. Both intervals use paired four-observed-quarter blocks over seed-averaged results. The gate has the best descriptive point estimate in the two 2020 shock quarters, **0.65109** versus **0.78345** always-adaptive. Across the other 13 shock quarters it scores **0.60360** versus **0.54899** always-adaptive. These slices support a distinction between the two exceptional quarters and the broader shock regime.

Forcing the selected gate to cap every example at its frozen weights improves shock loss by **0.01194** on average, with the interval spanning zero. Forcing bypass increases shock loss by **0.35369 [−0.03469, +1.03656]**. The corresponding bypass intervention agrees exactly on ordinary pairs, where the gate already never clips. These are same-weight diagnostics. The independently trained controls also reflect changes during optimization. [Paired results and interventions](summary.json)

From update 16 to 256, the selected gate’s shock calibration gap moves from **−12.64 to −3.56 percentage points**. The ordinary gap moves from **−4.39 to +3.73 points**. Negative values mean mean confidence is below mean accuracy. At the endpoint the fixed and always-adaptive shock gaps are **−2.00** and **−2.16 points**, respectively. The uncapped gate has a **+4.40-point** shock gap and greater confidence on its errors. Average calibration can hide substantial mistakes in high-confidence bins, so the figure shows both the trajectory and the final reliability diagram.

## Reproduction

Use Python 3.11 or later, NumPy, PyTorch and Matplotlib. Acquire the pinned publisher files under the names in [pack.py](pack.py). Publisher downloads can change over time. Public artifacts include hashes and aggregates.

| Local basename | Publisher file |
| --- | --- |
| `individual_rnresin.xlsx` | [Forecasts](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RNRESIN.xlsx?hash=489CA83C24166C456F6AAF6E406B6A24&sc_lang=en) |
| `first_second_third_rinvbf.xlsx` | [Release values](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/rinvbf_first_second_third.xlsx?hash=17555B60788656EC455F48EC6DB0C6D4&sc_lang=en) |
| `release_dates.txt` | [Survey release calendar](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/pinned/source /absolute/path/to/replay
python -BWerror plot.py /absolute/path/to/replay/summary.json /tmp/shock-only.png
```

Training ran on local CPU. The held replay verifies selected model hashes and pair-order symmetry. [Execution manifest](EXECUTION.sha256) · [Held evaluation receipts](held-receipts.json)
