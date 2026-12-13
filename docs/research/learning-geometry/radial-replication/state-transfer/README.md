# Where did the model learn the gain?

Changing how layer two trained changed what layer one learned. For the small dot model, the new states helped even when a different, matched layer two read them. The test did not establish that this works across widths or for radial scoring.

![Whole-model and intervention effects](transfer.png)

Each row uses 1,024 previously opened PNNL reports, 153,600 target positions, and six starts crossed with four orders. Both evaluation paths clamp the current-token weight. Only the second layer can go negative in the signed training arm. We substitute first-layer states on the identical prefix and hold the recipient and its development temperature fixed.

| Model | Whole gain | Insertion gain | Removal cost | Insertion over sham | Reverse sham cost vs own |
|---|---:|---:|---:|---:|---:|
| 192 dot | 6.220 | 1.716 | 2.782 | 2.867 | 1.172 |
| 192 radial | 4.436 | 1.036 | 1.992 | 2.086 | 1.060 |
| 384 dot | 6.291 | 0.384 | 1.308 | 1.264 | 0.921 |
| 384 radial | 4.964 | −0.302 | 0.439 | 0.464 | 0.793 |

Values in millinats per target. Shams average opposite rotations of the state change at equal length. Reverse shams perturb the signed-trained recipient. The [raw controls](shams.csv) include both directions.

For 192 dot the insertion gain had a paired adjusted interval of [0.363, 3.384]. Removal cost [1.320, 4.215] and insertion over sham [1.482, 4.475] were also positive. All three and total passed the joint loss and rank rule. For 192 radial removal and sham specificity passed, while insertion remained uncertain [−0.545, 2.515]. Neither wider model cleared insertion. This does not establish a width interaction.

The 192 dot insertion gain was smaller than the cost of the reverse swap. The difference was −1.066 [−1.510, −0.677]. Consequently a single fraction of the gain attributed to layer one would depend on which reader we chose. Coordinate mismatch remains possible.

[Protocol](PLAN.md) · [48 tests with simultaneous adjustment](tests.csv) · [Decisions](decision.log) · [Replay and independent audit](audit.log) · 24 completed L4 jobs, 11,195 GPU seconds

## Inspect the analysis

[Explore the four state and reader combinations](https://www.raulv.dev/KAM/results.html#state-transfer). Run `python decision.py` and `MPLBACKEND=Agg python effects.py` on the supplied tables. The release includes the analysis code and aggregate scores. Replaying the original GPU jobs also requires the private training and document arrays.
