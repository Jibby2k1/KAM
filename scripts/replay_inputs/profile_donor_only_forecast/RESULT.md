# The smaller correction misses when both source and fit are held out

A correction learned from two HotpotQA fits and applied to the omitted fit on **148 unlinked 2Wiki families** increases squared error by **0.261%** at quarter strength. The matched distance-preserving polar correction increases it by **0.270%**. Both simultaneous intervals exclude the registered **+1% improvement**. The full rotation raises squared error by **8.467%**. The identity baseline and all corrections use the same HotpotQA-only location and scale. [Frozen predictions](PROSPECT.md) · [Exact aggregate](donor-geometry-forecast.safe.json)

| Forecast | Held RMS per AUC coordinate | Relative reduction in held squared error | 95% interval |
| --- | ---: | ---: | ---: |
| Donor-calibrated identity | 0.00998683 | Reference | — |
| Full orthogonal map | 0.01040103 | −8.467% | [−9.651%, −7.321%], pointwise |
| Quarter straight move | 0.00999984 | −0.261% | [−0.520%, −0.001%], simultaneous |
| Quarter orthogonal projection | 0.01000030 | −0.270% | [−0.529%, −0.010%], simultaneous |
| Same-length shuffled direction | 0.00999058 | −0.075% | [−0.416%, +0.264%], pointwise |

[Figure](../../../docs/demo/media/donor-only-geometry-forecast.png) · [Vector PDF](../../../docs/demo/media/donor-only-geometry-forecast.pdf) · [Plot source](plot_donor_forecast.py)

Both quarter moves improve two of three omitted fit means. For the straight move the three changes are **−1.174%, +0.301%, +0.140%**, and for the orthogonal move they are **−1.182%, +0.296%, +0.126%**. All six fixed fit-and-query-map cells issue complete predictions. Resampling holds the fitted functions fixed and pairs whole 2Wiki families in their registered two 74-family folds.

The earlier split-within-source diagnostic established that own and transferred late moves overshoot an initially useful chord when the eventual corpus geometry can be calibrated on other families. Here every fitted quantity comes from other HotpotQA fits. The forecast misses on a new corpus and omitted fit using that single donor-only rule. This closes the specified forecast and its dependent new-source qualification. It leaves causal evidence use to the separate interventions. [Earlier diagnostic](../profile_coordinate_alignment/residual_cost/RESULT.md) · [Natural Questions intervention](../nq_source_span_confirm/PROTOCOL.md)

HiPerGator CPU job **54163449** issued the forecasts in **2 seconds**. Job **54163892** verified its completed prediction lock before reading the later 2Wiki profile plane and issued the aggregate in **1 second**. The safe result SHA-256 is `18dbb8d5b59f0f4ab29103c4700b508ff22881edf2fa4eab4c2335b2d7acd5e0`. [Execution and outcome barrier](EXECUTION.md)
