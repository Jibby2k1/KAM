# Learning the signed-cap blend on state and local spending revisions

The learned blend stayed close to its starting rule. Its held shock loss landed between the dev-tuned hard and fixed-form soft gates, and neither prespecified shock comparison passed. The matched GRU had the lowest log loss on both regimes.

## What was tested

This held test grades revised state and local government consumption and investment forecasts against the BEA third estimate. It uses a new economic target, with some survey respondents and calendar periods shared with the prior cap studies. Each fold holds out the scored forecaster IDs and places all test quarters after development. The source reconstruction is retrospective, with no verified contemporaneous public timestamp for each individual response. [Individual forecasts](https://www.philadelphiafed.org/surveys-and-data/rslgov) · [Official release vintages](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rgsl)

The learned gate starts from the earlier narrow soft rule. Its sigmoid logit uses the maximum observed revision size, lagged realized volatility and forecast disagreement. The three slopes and an intercept train end to end on the same factual log loss as the reader, with no auxiliary targets. The fitted probability blends capped and uncapped signed updates. The hard and fixed-form soft routing rules are unchanged from the preceding studies. For an active parameter match, each control instead trains four coefficients that use the same features to adjust the final logit scale. That temperature-style path starts as the identity. All models have 1,186 trainable parameters, matched random initialization and 24,576 paired targets per fit. Five seeds and four respondent folds give 260 total fits over the four single controls, eight development candidates, and the learned model. [Prespecified protocol](PROTOCOL.md) · [Source and split receipt](source-receipt.json)

Development selected the **85th-percentile hard threshold** and the **95th-percentile, narrow-temperature fixed soft gate**. Their development losses were **0.69549** and **0.69960**. The learned model kept its prespecified 75th-percentile initialization and trained the coefficients directly. These families therefore have different starting anchors. The selection receipt seals all fit hashes before held evaluation. [Development seal](selection.json)

## Held performance

| Model | Shock log loss | Ordinary log loss | All log loss | Shock confidence minus accuracy |
| --- | ---: | ---: | ---: | ---: |
| Learned blend | 0.55621 | 0.78017 | 0.74622 | 0.36 points |
| Hard gate | 0.55308 | 0.78065 | 0.74603 | -0.14 points |
| Fixed-form soft | 0.57138 | 0.79406 | 0.76079 | 1.60 points |
| Always adaptive | 0.54158 | 0.77593 | 0.74237 | 0.74 points |
| Fixed cap | 0.54151 | 0.77558 | 0.74252 | 0.86 points |
| Uncapped signed | 0.59940 | 0.80147 | 0.79209 | 5.00 points |
| Matched GRU | 0.50294 | 0.74207 | 0.71218 | 0.43 points |

The held panel has **2,526 pairs and 56 held IDs across 28 quarters**, including **716 shock pairs in 24 quarters**. The shock slice uses the same 80th-percentile training rule for every arm. Shock gain for learned versus hard is **−0.00313 [−0.01090, +0.00437]** nats per pair, and versus fixed-form soft it is **+0.01517 [−0.00539, +0.03976]**. Both intervals span zero. Against uncapped on ordinary pairs, the learned blend gains **+0.02130 [0.00557, 0.03695]**, clearing the preservation criterion. The GRU leads learned by **0.03810 [0.00597, 0.07491]** nats on ordinary pairs. The intervals come from paired four-observed-quarter blocks on seed-averaged effects.

The learned model finishes close to mean calibration on shocks, with confidence **0.36 points** above accuracy. Its ordinary gap is **16.23 points** versus **11.12** for the GRU. Ordinary loss for every final model is higher than a 50/50 predictor. The final reliability bins and earlier checkpoints show where the averages conceal variation.

## What the blend learned

From initialization to update 256, the mean capped weight moves from **89.79% to 88.32%** on shocks and from **15.59% to 14.89%** on ordinary revisions. The average effective slopes move from **(4.00, −2.00, 2.00)** to **(3.80, −2.23, 2.01)** for size, volatility, and disagreement, with an intercept change of **−0.10**. At frozen final weights, restoring the initial blend changes shock loss by **0.00014 [−0.00133, +0.00163]** nats as a gain of the learned routing over the initial rule. A training-mean constant blend also has no clear shock difference on this panel. In particular, the point improvement over the dev-selected fixed-form soft comparator cannot be attributed solely to updating the routing coefficients. The two models use different anchors and calibration paths.

In the routing figure, dotted lines show the dev-selected fixed-form soft fractions. Shading shows the observed ranges across seed averages on the left and across the 20 fold-and-seed fits on the right.

[Calibration and reliability across five checkpoints](../../../docs/demo/media/learned-blend-calibration.png) · [Learned coefficients and held routing](../../../docs/demo/media/learned-blend-routing.png) · [Aggregate receipts](summary.json)

## Replay

Use Python 3.11 or later with NumPy, PyTorch and Matplotlib. Place the publisher files under the basenames in [pack.py](pack.py) and verify the pinned hashes. Publisher downloads can change. The public archive includes code, sealed development decisions, and aggregates.

| Local basename | Publisher file |
| --- | --- |
| `individual_rslgov.xlsx` | [Individual survey forecasts](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RSLGOV.xlsx?hash=45C7DC2DE9FA2FBAA341E385815CBEBC&sc_lang=en) |
| `first_second_third_rgsl.xlsx` | [Archived release estimates](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/rgsl_first_second_third.xlsx?hash=79EADC51F637DBB770B17F2B8AEEF6FE&sc_lang=en) |
| `release_dates.txt` | [Survey deadlines and release dates](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/pinned/source /absolute/path/to/replay
python -BWerror plot.py /absolute/path/to/replay/summary.json /tmp/calibration.png /tmp/routing.png
```

Local CPU fits use matched random tapes. The held stage rechecks model hashes and verifies that reversing pair order negates the prediction logit. The analyst independently reconstructs the learned sigmoid weights from coefficients and held features. [Execution manifest](EXECUTION.sha256) · [Held evaluation receipts](held-receipts.json)
