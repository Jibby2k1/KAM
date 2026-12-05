# Adaptive caps for real forecast revisions

On a fresh residential investment target, the volatility-and-disagreement cap improved shock-revision log loss over the matched GRU. Its additional gain over the fixed cap was small and uncertain. The uncapped model ranked first on ordinary revisions. [Shock and ordinary calibration trajectories](../../../docs/demo/media/adaptive-cap-calibration.png)

## Design

Use two successive forecasts from the same Philadelphia Fed survey respondent. Predict which revised forecast comes closer to the BEA third estimate of annualized real residential investment growth. This is a new target within the same survey and economic calendar used for the GDP and consumption studies. Some anonymous forecaster IDs and macroeconomic shocks overlap those studies. Each fit excludes its test IDs and uses earlier target quarters. The reconstruction uses archived responses retrospectively. Historical individual-response publication times remain unverified. [Individual forecasts](https://www.philadelphiafed.org/surveys-and-data/rresinv) · [Release estimates](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rinvresid)

The adaptive cap rises with older realized volatility and falls with disagreement among the current forecasts. It uses the standard deviation of eligible third-release growth in quarters q−10 through q−3 and the mean absolute deviation of current forecasts from their median. For each fold, normalize both inputs by their training-quarter medians. In growth points, multiply the square root of `(1 + normalized volatility)/(1 + normalized disagreement)` by the one-point reference, then constrain the result to 0.25–4 points. All four readers receive both context features. The fixed cap clips the signed update input at one point. The other controls use the uncapped signed update and direct GRU readout. All arms have 1,182 parameters, start from identical random weights and see 24,576 matched targets per fit across five paired seeds and four source folds. There are 80 fits from scratch. [Frozen design and thresholds](PROTOCOL.md) · [Source and split receipt](source-receipt.json)

Shock revisions are pairs with at least one change at or above the fold’s 80th-percentile training cutoff, about **12 annualized growth points**. Ordinary revisions contain the rest. The entire held panel has **2,443 pairs, 56 held IDs, and 28 quarters**. The primary evaluation is the 256th update on **545 shock pairs across 16 quarters**. The paired four-observed-quarter intervals reflect shared targets and average over the five seeds. Confidence and accuracy are reported separately.

## Held comparison

| Model | Shock log loss | Ordinary log loss | Shock Brier | Shock confidence minus accuracy |
| --- | ---: | ---: | ---: | ---: |
| Adaptive cap | **0.66192** | 0.86537 | **0.23469** | **9.33 points** |
| Fixed cap | 0.67007 | 0.86758 | 0.23764 | 9.43 points |
| Uncapped signed | 0.85679 | **0.81267** | 0.26358 | 16.24 points |
| Matched GRU | 0.69600 | 0.89457 | 0.24502 | 12.17 points |

On shock revisions the adaptive cap improves over GRU by **0.03409 [0.00094, 0.07614]** nats per pair, meeting the registered 0.01-nat mean and positive lower-bound criterion. Four of five seed-level point estimates favor adaptive. Its improvement over the fixed cap is **0.00815 [−0.00262, +0.02025]**, and its improvement over the uncapped gate is **0.19487 [−0.05532, +0.56718]**. Both miss the criterion. Excluding 2020 Q2–Q3 gives a descriptive shock gain versus the GRU of **0.01090 [−0.00702, +0.03063]**. All four models have worse final ordinary-revision log loss than a 50/50 forecast. [Aggregate scores, trajectories, and paired deltas](summary.json)

Held shock loss reaches **0.68336** for the adaptive cap at update 128 and **0.66192** at update 256. By the endpoint, the adaptive model’s mean confidence on incorrect shock forecasts is **66.07%**, compared with **65.69%** (fixed), **71.06%** (uncapped), and **67.74%** (GRU). The ordinary calibration gap grows to roughly **20–22 points** in every arm. The figure tracks five saved checkpoints and shows final reliability bins whose point area reflects occupancy.

The median adaptive cap is **1.08 growth points** on shock pairs and **1.21** on ordinary pairs. For the two 2020 shock quarters it is **0.58**. Substituting the one-point fixed cap into the frozen adaptive model increases shock loss by **0.00802 [0.00003, 0.01592]**. This change isolates the readout intervention at the same weights and is distinct from training with a fixed cap. The effect is small compared with the uncapped model’s extreme shock errors.

## Replay

Use Python 3.11 or later, NumPy, PyTorch and Matplotlib. Acquire the pinned publisher workbooks and survey calendar, using the basenames below. Their hashes are in [pack.py](pack.py). The publisher can revise the downloadable files.

| Local basename | Public source |
| --- | --- |
| `individual_rresinv.xlsx` | [Survey forecasts](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RRESINV.xlsx?hash=F9DDD5DF71C01A216B2D46B8B2F59E7E&sc_lang=en) |
| `first_second_third_rinvresid.xlsx` | [Real-time release values](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/rinvresid_first_second_third.xlsx?hash=1DE297DAC7CE6C8E893D428D47A74329&sc_lang=en) |
| `release_dates.txt` | [Survey release calendar](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/source /absolute/path/to/replay
shasum -a 256 -c ANALYSIS.sha256
PYTHONPATH=../native_gdp_source_trust:../capped_consumption_revisions python -BWerror analysis.py /absolute/path/to/replay/tapes /absolute/path/to/replay/models /tmp/adaptive-summary.json /tmp/adaptive-receipts.json
python -BWerror plot.py /tmp/adaptive-summary.json /tmp/adaptive-cap.png
```

Fit and held stages use local CPU concurrency. Checkpoint hashes and equal initialization are verified. The held check confirms that reversing the pair negates the logit. Source rows and weights stay outside the public package. [Execution seal](EXECUTION.sha256) · [Fit receipts](receipts.json)
