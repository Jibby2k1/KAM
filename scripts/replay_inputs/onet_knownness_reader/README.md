# Frozen Llama readers on scoped O*NET title knownness

This study uses 96 separate calibration pairs and 96 held pairs. Each held pair keeps the same eight visible occupational records and compares a unique recorded title whose owner is in the bank with a unique recorded title whose owner is outside it. Every query uses two answer-letter orders. Each model has one abstention threshold selected on calibration and held fixed for the comparison.

| Held title presented once | Untouched Llama | Matched KAM | Matched dot |
| --- | ---: | ---: | ---: |
| Strict known-owner and absent-abstention pair | 15/96 (15.63%) | 44/288 (15.28%) | 51/288 (17.71%) |
| Exact known owner | 23.96% | 28.47% | 30.90% |
| Abstain for absent owner | 66.67% | 60.76% | 58.68% |
| Balanced known-owner and absence accuracy | 45.31% | 44.62% | 44.79% |
| Strict pair with repeated title | 13/96 (13.54%) | 39/288 (13.54%) | 47/288 (16.32%) |

The adapter columns average three fixed seeds on the same held pairs. The KAM minus dot strict-pair difference is **−2.43 percentage points** with a matched 95% interval over 11 occupation families of **[−6.43, +0.75]**. All three seed differences are negative. The primary favorable KAM gate required a gain of at least three points, a positive lower interval bound and positive effects in at least two seeds. Calibration recorded 28–31 correct joint pairs per arm. The decline on held data is consistent across all seven arms. The exact type-aware authority gets 96/96 held pairs. The lexical baseline abstains on all 96 absent views and all 96 known views, giving zero held pairs and 50% balanced accuracy. The model task concerns exact absence from the eight visible rows.

All seven calibration scores and seven held scores sealed before their respective scorer joins opened. The fixed reader checkpoints used one Joel RTX PRO 6000 each. Calibration GPU array 53752862, held GPU array 53756183 and separate CPU jobs 53755646 and 53758193 completed. See the [matched protocol](source/PROTOCOL_E220.md) and [source qualification](../onet_singleton_known_absence/README.md).

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` to verify source, custody and independently recompute reported counts and the primary gate. Family resampling requires the private rows. The preserved source and aggregate package omits the token wires and scorer rows.
