# Does a forecaster's past accuracy help on new ECB inflation revisions?

The two fitted scorecards picked the closer forecast on about 59% of held pairs. Both assigned high confidence to too many wrong choices and lost to a 50/50 forecast on log loss. Adding past errors further increased log loss, with the same direction in each of the five held years.

![Three panels show that the 50/50 predictor has the lowest log loss, confidence exceeds accuracy in the higher bins, and past errors raise loss in all five target years.](../../../docs/demo/media/ecb-source-history.png)

## What the reader could observe

The same forecaster gives a rolling two-year inflation forecast, followed four survey rounds later by a one-year forecast for the exact same target month. Compare two respondents who revised the same target. The label identifies which updated point forecast comes closer to the first eligible archived ECB real-time-database value, with half credit for ties. The archive timestamp can lag the actual Eurostat release. The model can use only earlier errors whose outcome already appears in the ECB database strictly before the new round starts. The pair is reconstructed as observable to the survey collector by the round's close. Public availability of each respondent's contribution at that time is unverified. [ECB forecasts and round dates](https://www.ecb.europa.eu/stats/ecb_surveys/survey_of_professional_forecasters/html/all_data.en.html) · [ECB vintage documentation](https://data.ecb.europa.eu/data/datasets/RTD/data-information)

Each fold assigns forecasters to disjoint fit, development and test roles. The target cutoffs are 2003–2011, 2014–2018 and 2021–2025. An audit checks that the last available outcome in each earlier role predates the earliest decision in the next. Development chooses a ridge penalty separately for the forecast-only model and the model with past errors. The 2,564 held pairs cover 20 target months and share factual outcomes within months. Summaries give each target month equal weight. Uncertainty resamples complete target-year blocks. Only five years are available. [Intake and split rules](INTAKE.md) · [Source and time audit](qualification.json) · [Fitting and decision rules](REFERENCE.md)

## Held outcomes

| Forecast | Log loss (nats/pair) | Brier | Tie-aware accuracy |
| --- | ---: | ---: | ---: |
| 50/50 | 0.69315 | 0.25000 | 50.00% |
| Forecast geometry and history availability | 0.78527 | 0.26842 | 58.74% |
| Same inputs plus earlier errors | 0.79468 | 0.27136 | 58.87% |

Earlier errors yield a loss reduction of **−0.00941 nats per pair** with a five-year block interval of **[−0.01506, −0.00375]**. The sign stays negative when leaving out any one target year. Exchanging past errors while preserving both presented forecasts and an identical audit-month roster moves predicted probabilities by **2.43 percentage points** across **789 pairs**. The exchanged loss minus the unmodified loss is **−0.00561 [−0.01952, +0.00831]**. Predictions respond to the history. Correct assignment of that history fails the registered performance threshold on this panel. [Held aggregate](held.json) · [Per-year effects](by-year.json)

A simple check explains how these observations can coexist. A model that assigns 90% confidence and is correct 60% of the time has mean log loss `−0.6 log(0.9) − 0.4 log(0.1) ≈ 0.984` nats. A fair 50/50 prediction has loss `log 2 ≈ 0.693`. The ranking alone says little about whether the reader learned how confidently to use evidence. This test evaluates specific historical-error features and a regularized reference under a source and time shift. It does not estimate the best score possible from all observable source information.

## Replay

Download the two public publisher inputs into `raw/` beside the scripts. Use the [ECB microdata ZIP](https://www.ecb.europa.eu/stats/prices/indic/forecast/shared/files/SPF_microdata_by_variable.zip) as `microdata.zip` and the [ECB vintage CSV](https://data-api.ecb.europa.eu/service/data/RTD/M.S0.N.P_C_OV.A?includeHistory=true&format=csvdata&startPeriod=1999-01&endPeriod=2025-12) as `hicp-rtd.csv`. The publisher may update its current downloads. Check the captured hashes before claiming exact replay. The public archive contains aggregate metrics and model coefficients. Source rows and pair-level predictions stay with the publisher or on the research machine.

```sh
shasum -a 256 -c INTAKE.sha256
shasum -a 256 -c PRE_HELD.sha256
OPENBLAS_NUM_THREADS=1 python3 qualify.py raw replay-qualification.json
OPENBLAS_NUM_THREADS=1 python3 reference.py fit raw replay-selection.json
OPENBLAS_NUM_THREADS=1 python3 reference.py held raw replay-selection.json replay-held.json
cmp qualification.json replay-qualification.json
cmp selection.json replay-selection.json
cmp held.json replay-held.json
```

The local independent replay matched all three files byte for byte. Different numerical environments may yield last-digit differences. The source checks require Python with NumPy for fitting, plus Matplotlib for the optional figure script.
