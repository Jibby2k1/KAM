# Soft signed caps on fresh federal-spending revisions

The dev-tuned soft gate reduces shock loss against the uncapped gate and the GRU. Its shock loss is close to the hard gate, and it misses the registered shock improvement criteria against hard and always-adaptive. It also misses the ordinary-revision preservation criterion against uncapped.

## What was tested

Two forecasts from each Philadelphia Fed survey respondent target the same quarter of real federal government consumption and gross investment. We compare two updated quotes against the BEA third release. Each fold fits on earlier quarters and excludes the held IDs. These are new outcomes within the same survey and calendar used by the prior cap studies, so some anonymous forecasters and economic shocks overlap. The archive makes the reconstruction retrospective. Historical public availability of individual survey responses remains unverified. [Individual federal-spending forecasts](https://www.philadelphiafed.org/surveys-and-data/rfedgov) · [Official real-time records](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rgf)

The soft gate computes a common blend weight for each pair. Higher revision magnitude and disagreement move the signed input toward the adaptive cap. Higher past volatility moves it toward the raw revision at the same observed magnitude and disagreement. The hard gate clips at a binary threshold on revision magnitude. Both controls use the same adaptive cap. All models see the same regime inputs and share the same 1,182-parameter architecture, initialization and training targets. Training covers five paired seeds and four folds. Each fit sees 24,576 sampled examples. Four soft and four hard candidates are fitted from scratch alongside four matched controls. The soft grid has two threshold anchors and two transition widths. The hard grid has four cutoffs. [Registered protocol](PROTOCOL.md) · [Pinned source and splits](source-receipt.json)

Development selected the **75th-percentile anchor for both gates**. The shared fold thresholds are **5.00–5.24 annualized growth points**. The soft gate chose a sigmoid temperature of **0.25** on the log-ratio score. Development log loss was **0.63487** soft and **0.62897** hard. The exact settings and all fit hashes were sealed before held scoring. [Development selection](selection.json)

## Held comparison and calibration

| Model | Shock log loss | Ordinary log loss | All log loss | Shock confidence minus accuracy |
| --- | ---: | ---: | ---: | ---: |
| Soft gate | 0.68236 | 0.71388 | 0.70325 | 6.90 points |
| Hard gate | 0.68056 | 0.71554 | 0.70613 | 4.44 points |
| Always adaptive | 0.68955 | 0.72126 | 0.71135 | 6.69 points |
| Fixed cap | 0.69632 | 0.72393 | 0.71502 | 7.70 points |
| Uncapped signed | 0.80446 | 0.70977 | 0.72985 | 17.47 points |
| Matched GRU | 0.72940 | 0.73876 | 0.73363 | 10.98 points |

The full panel contains **2,478 pairs, 56 held IDs, and 28 quarters**. The shock slice has **490 pairs in 23 quarters**. The soft gate's paired shock gain is **−0.00180 [−0.01779, +0.01322]** nats versus hard and **+0.00719 [−0.00997, +0.02844]** versus always-adaptive. Shock gains over uncapped and GRU are **+0.12209 [+0.05217, +0.18099]** and **+0.04703 [+0.02498, +0.07076]**. On ordinary pairs, the gain over uncapped is **−0.00411 [−0.01771, +0.00862]**, missing the lower bound of −0.01 required for preservation. These are paired four-observed-quarter bootstrap intervals on seed-averaged changes. Lower log loss is better.

At the final checkpoint, soft shock Brier is **0.24401** and confidence on incorrect shock predictions is **61.15%**. Hard gives **0.24322** and **61.08%**. Mean shock confidence exceeds accuracy by **6.90 points** for soft and **4.44** for hard. On ordinary revisions, the soft gap grows to **8.43 points** and every arm finishes above the log loss of a constant 50/50 prediction. Soft has the lowest all-pair mean loss. Its **+0.00287** descriptive gain over hard is smaller than the registered 0.01-nat practical threshold for the primary shock comparisons.

The shock definition is above both fitted thresholds, so the hard gate caps every labeled shock. The soft gate assigns **88.82%** mean weight to the capped update on shocks and **13.21%** on ordinary pairs under quarter weighting. All 490 shock weights exceed one-half. Hardening at one-half therefore has the same effect as fully capping these shock pairs at fixed soft weights. Either intervention changes shock loss by approximately **−0.00029 nats** as a gain of the original soft gate over the intervention, with an interval spanning zero. This confirms that the soft rule’s extra flexibility at held shocks contributes little to loss at these weights.

The two regime rows in the figure use the same 80th-percentile training threshold for every model. Markers follow five saved optimizer ages, and the last column shows reliability bins with point size proportional to occupancy. [Calibration trajectories](../../../docs/demo/media/soft-cap-calibration.png) · [Paired score and calibration data](summary.json)

## Replay

Use Python 3.11 or later, NumPy, PyTorch and Matplotlib. Acquire the pinned files under the local names in [pack.py](pack.py). Publisher assets can change over time. The pack includes hashes and paired aggregates.

| Local basename | Source |
| --- | --- |
| `individual_rfedgov.xlsx` | [Individual survey forecasts](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RFEDGOV.xlsx?hash=EC0B01ACB0B6C81716CFE69D2EFDEBC4&sc_lang=en) |
| `first_second_third_rgf.xlsx` | [First, second and third official release estimates](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/rgf_first_second_third.xlsx?hash=DFCFB283393080734DA51645C103EF02&sc_lang=en) |
| `release_dates.txt` | [Survey release calendar](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/pinned/source /absolute/path/to/replay
python -BWerror plot.py /absolute/path/to/replay/summary.json /tmp/soft-cap.png
```

Both execution and independent replication use local CPU concurrency. The sealed held stage verifies all fitted checkpoint hashes and checks that pair reversal negates its logit. The reference replay reconstructs the mixing fraction independently from each held tape. [Execution manifest](EXECUTION.sha256) · [Held receipts](held-receipts.json)
