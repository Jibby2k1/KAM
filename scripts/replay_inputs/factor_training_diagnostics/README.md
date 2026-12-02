# Separating feature scale from missing factor signal

The two fitting objectives from the preceding study use a four-dimensional normalized feature. This follow-up first reproduces every recorded development endpoint across 120 checkpoint ages and fits. It then calibrates the frozen outputs on 96 generated directions and assesses them on 192 disjoint directions, with all 16 combinations of cue signs for each direction. [Original factor supervision comparison](../factor_supervision_development/README.md) · [Frozen design](PROSPECTIVE_E337.md)

At the final checkpoint, simple positive diagonal calibration passes the registered gain threshold on three of four architecture-by-factor comparisons. The strongest gain is **+0.3449 R² [0.3078, 0.3871]** for widened dot's second factor. Neither a sign-flexible probe, an affine probe across both blocks, nor access to the raw unnormalized feature yields a registered practical gain beyond its corresponding control. The largest mean raw-minus-normalized difference in magnitude is **0.00260 R²**.

**Zero of five** seeds in either architecture reach 0.25 affine R² on both blocks in the same terminal fit. Averaging the weaker block of each seed gives 0.0481 for the K4 bank and approximately zero for widened dot. Aggregate strength in a single block can average over runs that learned different pieces. The results support incomplete two-factor recovery along with coordinate calibration error. The optimizer mechanism and native transfer remain open. [Full coefficients, intervals, ranks and scope](READOUT_E337.md) · [What matching energy can bound](../normalized_walsh_factor_bound_lean/README.md)

The generated physical canary job 53803710 passed. Replay job 53803749 completed in 15 seconds on an L4, with 10.81 seconds in the application. All 120 original endpoints and all balanced-support checks replay exactly. Both earlier and new held roles stay closed. The [manifest](E337_STAGE.sha256) pins the complete run stage and its exact parent files. The public code and safe receipts can be combined with the pinned parent stages for a generated replay.

The [independent checker](verify_safe_e337.py) verifies the record digest, snapshot roster, gate arithmetic, parsed ranks and direct covariance. Its report does not replay the uncertainty draws from individual loss rows or rerun the checkpoints. The uncompressed aggregate SHA-256 is `695975ceb27183870ee2a8052562b1ddfcb4743dc2ba957bf36b68889a300222`.

```sh
receipt=$(mktemp)
gzip -dc development-telemetry.safe.json.gz > "$receipt"
python3 -B verify_safe_e337.py "$receipt" PROSPECTIVE_E337.md
rm "$receipt"
```
