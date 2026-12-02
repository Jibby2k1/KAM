# Diagnose why frozen features fail to support causal ridge adaptation

The physical L4 run replays all 20 original development endpoints and frozen tensor commitments before opening two new 384-episode generated tapes. Calibration selects a separate regularizer for each basis. Assessment uses those choices once. No model parameter changes. The two original E290 held domains stay sealed after the joint development failure. The new tapes have zero overlapping complete supervised rows or input-only episodes with prior roles or each other. All bare nine-token tuples remain drawn from the original, exhausted finite alphabet.

The ideal known-feature Gaussian model has precision ratio 0.25. A donor trajectory replaces earlier labels with labels from a distinct paired episode while leaving the scored targets and features fixed.

| Feature basis | Prior-only late nMSE | Genuine labels at 0.25 | Donor labels at 0.25 | Calibration choice | Late nMSE at chosen value | Original separately fitted static |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| True teacher features | 0.56479 | 0.15225 | 1.17188 | 0.25 | 0.15225 | — |
| Raw scalar features | 0.96947 | 1.23460 | 1.19178 | Infinity | 0.96947 | — |
| K4 adaptive encoder | 0.92858 | 0.97994 | 1.03342 | Infinity | 0.92858 | 0.70893 |
| T1 adaptive encoder | 0.96778 | 1.03877 | 1.03419 | Infinity | 0.96778 | 0.75662 |

Compared with the same adaptive checkpoint's prior, the fixed 0.25 solve increases late nMSE by **+0.05136 [+0.00750, +0.08092]** for K4 and **+0.07099 [+0.05770, +0.08445]** for T1. With true teacher features, the same comparison improves by **−0.41255 [−0.45007, −0.37601]**. Genuine versus donor prefixes gives **−1.01963 [−1.10738, −0.93595]** for the teacher. The corresponding learned-feature contrasts are **−0.05348 [−0.17487, +0.01973]** for K4 and **+0.00458 [−0.01947, +0.02634]** for T1. Even after selecting infinity, K4 and T1 exceed their respective original static error by **+0.21964** and **+0.21116**. The learned architecture contrast at that selection is **−0.03920 [−0.11833, +0.00385]**. Intervals pair model seeds and donor-episode dyads on 8,192 common draws, conditional on the frozen calibration choice.

Calibration-only orthogonal alignment of the learned features to the teacher and insertion of the teacher prior changes the fixed 0.25 result by **+0.00028** for K4 and **−0.00035** for T1. Co-rotation of each original prior and its features changes any scored prediction by at most **3.72 × 10⁻¹⁵**, as expected for an isotropic ridge penalty. The study locates the remaining issue in the geometry or recoverability of this frozen feature layer for this readout. Supervised decodability and different feature layers remain open. There is no new held-test promotion.

UF DSI job `53786894` completed in **13 s** including the wrapper. Application time was **7.88 s**, peak reserved GPU allocation **60 MiB**. Run `python3 -B verify_e303.py` to check receipt digests, all original terminal metrics, role boundaries, calibration choices, nMSE normalization and per-seed contrast arithmetic. Resampling and GPU reruns require the registered original owner-side staged sources and fitted weights. The public source subset includes the frozen protocol, exact stage commitments, generated CPU fixture, diagnostic functions and all three safe receipts. [Protocol](PROSPECTIVE_E303.md) · [Checksums](SHA256SUMS) · [Original result](../joint_prefix_ridge_development/README.md)
