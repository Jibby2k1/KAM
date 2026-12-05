# Does knowing which forecasts share a model improve uncertainty estimates?

We tested whether a forecast should treat different runs from one weather model differently from runs from different models. Given those family labels, a calibrated density model learned to weight the two kinds of variation differently. It scored **10.61014 nats per held case**, against **10.60865** for the best pooled control selected on development. Its paired gain was **−0.00149 [−0.01707, +0.01394]** with a 95% storm-block interval. This missed the prespecified +0.02-nat improvement.

![Unseen ensemble family combinations have gains in both directions. Both models' nominal 80% regions cover around 88% of their held positions. Exchanging lineage labels has an uncertain loss effect.](../../../docs/demo/media/ensemble-lineage.png)

## What was held fixed

The NOAA archive records individual perturbed track forecasts from GEFS, ECMWF EPS and UKMET MOGREPS-G. Select four distinct member centers per family at matched 24-hour forecast horizons by a fixed, outcome-blind hash rule. For each fit, show both models the same eight tracks and give both the same mean forecast. Only their predictive covariance differs. The lineage model estimates one scaling for variation within each family and another for the separation between families. The control uses pooled variation without model tags. Development chooses among isotropic, pooled and three-parameter pooled candidates. [NHC model guide](https://www.nhc.noaa.gov/modelsummary.shtml) · [ATCF archive](https://ftp.nhc.noaa.gov/atcf/archive/)

Train on **310 cycles** from 2019–2022, select the pooled control on **133 cycles** from 2023, and score **216 cycles from 28 held storms** in 2024–2025. Each of three fits is trained on one family pair and scored on the other two on later storms. Each held pair introduces one absent model family. It shares the other family with training. Every cycle can appear in multiple pairings, so resampling treats whole storms as the unit and stratifies by basin. The same archive supplied an earlier study with different forecast aids and a ranking target. The present analysis concerns a bivariate position density. This is a retrospective forecasting reference and does not establish availability of every member at historical advisory issuance. [Frozen protocol](PROTOCOL.md) · [Selected fits](fit-seal.json)

| Held measure | Pooled control | Lineage model |
| --- | ---: | ---: |
| Log loss, nats per case in the common local chart | 10.60865 | 10.61014 |
| Coverage of nominal 80% ellipses | 88.36% | 88.14% |

Swapping labels in a deterministic four-and-four reassignment keeps all eight tracks, the eventual position and the fitted parameters fixed. It increases lineage-model loss by **0.01447 [−0.00295, +0.02953]** nats per case. The pooled control is invariant to the swap. Its result is consistent with weak use of the correct assignment under this specification. The experiment leaves open models that use family provenance to choose the forecast center, carry information across cycles, or condition on a separate diagnostic observation. [Held aggregate and all six transfer contrasts](held.json)

## Geometry and exact checks

For two equal-size groups, their pooled population covariance is the average within-family covariance plus the outer product of the two family means' difference divided by four. Both models have the same total scatter at the input. The grouped model can decide how to scale the two terms. If a source's members are copied with equal multiplicity, that family's normalized moments stay fixed. A pooled mean can shift simply because one family contributed more copies. Lean verifies the scalar covariance identity for each projected direction and both replication identities. These identities describe representation and weighting. They do not imply a log-score gain. [Lean source](EnsembleLineage.lean) · [Compiler and axiom receipt](lean-verification.txt)

## Replay

Use the pinned a- and b-deck archive from the [previous NOAA comparison](../nhc_track_revision_trust/RESULT.md#replay). The new fit receipt rechecks both deck hashes and the plotting script consumes only aggregates. The local fit and held score were each repeated. Both receipts matched byte for byte.

```sh
export PYTHONPATH="../nhc_track_revision_trust"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 ensemble.py audit /path/to/pinned-archive /tmp/ensemble-replay-coverage.json
python3 ensemble.py fit /path/to/pinned-archive /tmp/ensemble-replay-fit.json
python3 ensemble.py held /path/to/pinned-archive /tmp/ensemble-replay-held.json --receipt /tmp/ensemble-replay-fit.json
```
