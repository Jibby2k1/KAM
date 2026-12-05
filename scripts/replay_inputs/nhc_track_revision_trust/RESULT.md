# Source provenance on real tropical cyclone forecast revisions

Past errors changed the estimated odds of which storm forecast would be closer. They produced little change in held log loss. The pooled provenance gain was **0.00254 nats per pair**, with a storm-clustered 95% interval of **[−0.00964, +0.01517]**. This missed the registered 0.01-nat mean and positive lower-bound criterion. The effect concerns within-storm track errors against earlier operational advisory centers. [Calibration, held-group effects and frozen swaps](../../../docs/demo/media/nhc-revision-provenance.png)

## What was visible

The National Hurricane Center archive provides early model guidance and retrospective best tracks. For each aid, compare its current 24-hour forecast and its 36-hour forecast issued one 12-hour step earlier. Both refer to the same verifying time. Compare two updated forecasts against the same final best-track center, using great-circle distance, and predict which is closer. Exact ties contribute one-half. Before the prediction, we can compare older forecasts whose verifying time has already passed with the original operational advisory center. Those provisional errors are the provenance signal. The latest eligible advisory cycle is 12 hours before the decision. Its best-track replacement stays out of the inputs. The qualification treats these times as operational cycles. It does not establish when every individual guidance file became public. [Official archive](https://ftp.nhc.noaa.gov/atcf/archive/) · [Forecast verification definition](https://www.nhc.noaa.gov/verification/verify2.shtml) · [Early guidance timing and model families](https://prod-west-nhc.woc.noaa.gov/modelsummary.shtml)

The filename-hash capture contains 126 storms across the Atlantic and eastern North Pacific from 2019 through 2025. Fit on 2019–2022, choose penalties and calibration on 2023, and evaluate on 2024–2025. One family group contains COAMPS-TC, GFS and HWRF. The other contains ECMWF, HMON and UKMET. In each cross-fit, both held sources belong to the group excluded from fitting and validation. This splits forecast systems by identifier. Some systems share upstream meteorological inputs. A checked receipt records 1,378 eligible forecast pairs and 28 distinct held storms in the pooled result, including 14 from each basin. Scores weight storms equally, and bootstrap resampling is stratified by basin. Many pairs in the same storm share the verifying center. [Reference protocol](REFERENCE_PROTOCOL.md) · [Split counts and hashes](split-receipt.json)

The initial intake label for technique CTCI was corrected from CMC to COAMPS-TC after checking the publisher’s technique table. The same CTCI forecasts remained in the same fold. No Canadian CMCI forecasts were substituted. The corrected label changes some neutral pair orientations, and the comparison reproduces to within (10^{-8}) nats. [NOAA technique definitions](https://vlab.noaa.gov/documents/17693964/36850290/hfip-annual-report-2021-2022-final.pdf#page=70) · [Correction log](ALIAS_CORRECTION.md)

## Held results

| Reference | Log loss (nats/pair) | Brier | Accuracy |
| --- | ---: | ---: | ---: |
| Forecast geometry and audit masks | 0.67209 | 0.23747 | 60.91% |
| Same inputs plus audit errors | 0.66954 | 0.23702 | 60.78% |
| Simple historical-error weighting | 0.69507 | 0.24946 | 49.74% |

The Atlantic estimate was **+0.01204 [−0.00843, +0.03388]**. The eastern Pacific estimate was **−0.00696 [−0.01918, +0.00645]**. The basin comparisons are descriptive. The matched exchange keeps both pairs of forecasts fixed and exchanges only nonempty, equal-mask histories. Across **733 pairs**, this moved predictions by **3.55 percentage points** on average. The swapped-minus-correct loss change was **−0.00842 [−0.02406, +0.00625]**. The pooled data show measurable sensitivity to the history and ambiguous predictive value. The registered gate determines whether to fit a new signed/GRU comparison on this archive. This panel fell below it. [Paired results](result.json) · [Calibration and exchange data](visual.json)

The construction uses a symmetric ranking. Interchanging the sources negates the feature vector and logit. Lean verifies that for equal-norm coordinates, squared chord-distance ranking is dot-product ranking, using the exact identity for the chord. On a unit sphere the chord increases with angular distance for angles from zero to pi. The scoring program calculates the angle directly and checks the feature symmetry and antimeridian cases. [Lean geometry](TrackGeometry.lean) · [Compiler and axiom audit](lean-verification.txt)

## Evidence across both natural studies

On the GDP forecasts, a matched GRU beat the full signed-product reader. The frozen follow-up tests why. Clipping the signed readout input to one annualized growth-rate point lowered held loss from **0.78709** to **0.67243** against **0.67470** for the original GRU. The overall interval for the cap’s gain over the uncapped signed model spans zero. Errors became sharply less confident in the two 2020 shock quarters. A similar recovery with history errors masked ties that behavior to the revision update itself. Together the GDP and track studies recommend calibrating the importance of provenance against a forecasting objective before attributing a gain to signed trust. Each result applies to a defined history feature, target and set of natural sources. [Frozen GDP interventions](../native_gdp_source_trust/FROZEN_RESULT.md) · [Original GDP learning curves and matched architectures](../native_gdp_source_trust/RESULT.md)

## Replay

The archive payloads remain at the publisher. The bundled roster fixes the selection. Preserve the names and bytes in the pin manifest. The capture utility can attempt reacquisition using the recorded roster in a fresh directory. Archive objects can be revised by the publisher.

Use Python 3.11 or later, NumPy and Matplotlib. From this directory, with the captured decks and the pinned `sources.json` in one directory:

```sh
shasum -a 256 -c PRE_REFERENCE.sha256
shasum -a 256 -c REFERENCE_EXECUTION.sha256
python -BWerror pack.py /path/to/pinned-archive /tmp/nhc-tapes
python -BWerror verify.py /tmp/nhc-tapes
python -BWerror reference.py dev /tmp/nhc-tapes /tmp/nhc-dev.json
python -BWerror reference.py test /tmp/nhc-tapes /tmp/nhc-result.json --seal /tmp/nhc-dev.json
python -BWerror visual.py /tmp/nhc-tapes /tmp/nhc-dev.json /tmp/nhc-result.json /tmp/nhc-calibration.json /tmp/nhc.png
```

The raw tracks and row-level features stay outside the replay package. The archived public artifacts give source pins, receipts and aggregate scores. [Roster](archive/roster.json) · [Content pins](archive/sources.json)
