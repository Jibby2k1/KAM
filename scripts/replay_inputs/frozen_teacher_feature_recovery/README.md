# Probe recovery of the signed teacher coordinates from frozen encoders

The study exactly replays the 20 E290 final development endpoints and verifies all terminal model states. Small affine and shallow SiLU probes train on detached features from the ten frozen adaptive encoders. Probe supervision supplies generated teacher coordinates. The original adaptive and static models remain frozen, and probes receive no episode target responses while fitting.

The direction split partitions all **6,561** four-scalar tuples by primitive direction and keeps all 16 sign patterns with that direction. Fit, calibration and assessment have **3,524 / 1,173 / 1,160** directions and **768 / 384 / 384** episodes. The assessment directions are unseen by these probes. The original encoders saw the full finite input alphabet. Calibration chooses the probe and regularizer before assessment. The co-generated signed coordinates supply an oracle and normalized unsigned scalars supply a blind control.

| Representation | Mean teacher R² | Highest seed R² | Prefix ridge | Prior-only late nMSE | Selected late nMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| K4 after four-coordinate head | 0.04145 | 0.19522 | 2 | 0.94420 | 0.93001 |
| K4 pre-head width 32 | 0.04504 | 0.20797 | 1 | 0.94124 | 0.92596 |
| T1 after four-coordinate head | 0.00440 | 0.02273 | 1 | 0.97925 | 0.97848 |
| T1 pre-head width 32 | 0.01689 | 0.05379 | 1 | 0.97381 | 0.97095 |
| Raw unsigned scalars | −0.00008 | — | 0.125 | 0.98346 | 0.98351 |
| True signed coordinates | 1.00000 | — | 0.25 | 0.63327 | 0.15907 |

The registered recovery gate requires teacher R² at least **0.25**, a late error decrease of at least **0.05** in at least four of the same five seeds, and a crossed paired interval below zero. Every learned representation misses, with zero joint qualifying seeds. One K4 seed gains **0.07111 / 0.07644** late nMSE through prefix conditioning at the compact and earlier layers. The aggregate gain is uncertain. K4 pre-head selected minus prior-only nMSE is **−0.01528 [−0.04768, +0.00035]**. For T1 pre-head it is **−0.00286 [−0.00708, +0.00013]**. The oracle contrast is **−0.47420 [−0.51567, −0.43452]**, and donor episode labels raise its chosen late error to **1.21292**. Both pre-head versus post-head R² intervals span zero. Intervals pair five seeds and 192 donor dyads where applicable. The feature fitted under the tested objective offers limited recovery under these probe families and directions. Other decoders and training objectives remain distinct experiments.

UF DSI L4 job `53789586` completed in **28 s**, including **23.32 s** application time and **92 MiB** peak reserved CUDA memory. Run `python3 -B verify_recovery_e308.py` to verify the released custody chain, R² calculations and prespecified decisions. The rendered protocol trims one trailing space. The compressed original preserves the SHA-256 commitment used by the job. Both original E290 held domains remain closed. [Protocol](PROSPECTIVE_E308.md) · [Exact registered bytes](protocol-registered.md.gz) · [Oracle controls and seed results](aggregate.json) · [Checksums](SHA256SUMS)
