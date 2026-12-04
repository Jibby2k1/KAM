# A fitted rotation raises late held prediction error

The 32-coordinate orthogonal map worsens prediction of late evidence-rank profiles in **all 24** matched fit, arm and held-fold comparisons. This repeats on the 138 HotpotQA and 148 unlinked 2Wiki families used in the earlier stability analyses. In each comparison the fitted center and scale stay the same, and the identity map preserves the original coordinate directions. [Frozen analysis](PROSPECT.md) · [Public aggregate](held-coordinate-procrustes.safe.json)

| Source | Mean held RMS per coordinate, identity → same-arm map → opposite-arm map | Mean late squared error increase, same arm | Mean late squared error increase, opposite arm |
| --- | --- | ---: | ---: |
| HotpotQA | 0.008909 → 0.009347 → 0.009429 | +10.12% | +12.10% |
| 2Wiki, unlinked | 0.009722 → 0.010298 → 0.010351 | +12.21% | +13.38% |

Relative effects average the 12 individual fixed-cell ratios per source. The same-arm map increases late error by 5.48–16.95% on HotpotQA and 9.30–18.61% on 2Wiki. The opposite-arm map increases late error by 4.43–20.12% and 6.33–16.91%, respectively. All late cells fall below the 10% improvement screen. The three rank cutoffs all retain 32 directions and give the same predictions.

All **72** earlier and later matched maps outperform all **256** same-stratum shuffled fits for their cell. Matching question identities matters when estimating the geometry, while correcting with the fitted orthogonal map still increases prediction error late relative to the simpler identity model. Pair distances and component thresholds move little as training proceeds. The direction of the remaining coordinate error fails to transfer under the tested rotations. [Distance and connected-group result](../profile_component_stability/RESULT.md)

The two fixed display axes, mean evidence rank and half the shallow-minus-deep difference, capture **9.84–22.95%** of the late squared profile movement. The figure therefore uses full-space prediction errors. This is a descriptive comparison across fixed fits and shared family folds. It measures evidence score coordinates without model-answer outcomes. HiPerGator job **54159646** completed in **8 seconds** on one UF-DSI CPU. The released aggregate SHA-256 is `3b26ad8dd104b6989779e3156ab8304e325d50c87879c467c830f8852a323493`. [Figure](../../../docs/demo/media/held-coordinate-alignment.png) · [Vector PDF](../../../docs/demo/media/held-coordinate-alignment.pdf) · [Plot source](plot_coordinate_alignment.py) · [Replay](OWNER_REPLAY.md)

## The signed direction of a proposed move matters

A forecast improves by twice the proposed correction’s inner product with the old error minus the squared size of the correction. This identifies two ways to increase error. A correction can point away from the later state, or it can point towards it and travel too far. The published rotation errors alone leave that split unresolved. The checked example fits a two-point training reflection exactly and preserves the held pair distance. Its held squared error still rises from \(1/32\) to \(17/32\). [Lean proof and arithmetic example](formal/held_gain/VERIFICATION.md)

The exact error decomposition finds a positive directional component and full-size overshoot in all 48 late same-arm and opposite-arm comparisons. [Measured direction and size](residual_cost/RESULT.md)
