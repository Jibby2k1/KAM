# Can we predict a head’s later role early in training?

On the opened PNNL panel, suppressing older information in the least-local second-layer head hurt prediction more than doing so in the most-local head. Selecting heads at the end tells us little about when that role became predictable. This diagnostic asks whether the identity chosen after 32 updates already predicts the final intervention cost, and whether it improves upon choosing at initialization.

## What stays fixed

Replay all 48 width-192 plain recent-prior fits from xpieceheadmatch-v1. Keep the same three heads per layer, six starts 50111 through 50116, four orders, two scorers and two passes. Keep the same development calibration at each checkpoint. Use only the first eight development windows to select a head, by smallest average attention mass on the latest three positions over 150 queries. Break ties by lowest index. Keep head identity within each fitted network throughout. Different initializations do not have a common head ordering. Each PNNL report contributes 150 targets and has unit weight.

At 0, 32, 128, 512, 1024, 1536 and 2048 completed updates, intervene separately in every head of both layers. Renormalize onto the current and two previous keys, leaving earlier queries with fewer than three positions unchanged. Run the rest of the network normally. Compare to the unedited prediction using calibrated NLL and natural log rank. Never refit temperature for an edit. Each head is evaluated in isolation, so these costs cannot be added to estimate joint benefit.

## Checks and interpretation

Before interpreting outcomes, verify identical training traces, development masses, calibration and clean scores against the earlier record at each checkpoint. Require final agreement with all previously measured extreme-head suppression outcomes within 1e−10 per report, restored clean predictions, prefix invariance and the prior final control arrays. The prior study contains no middle-head suppression. The new statistic compares the selected head with the mean of both alternatives. The paired cost gap for a randomly chosen head has expectation zero when selection is uniform given the costs.

Apply STATS.md. The first held checkpoints were fixed in the original training code. We had observed example development masses and the prior extreme-head endpoint comparison before this protocol. The evidence is exploratory. Intermediate costs and late selection can identify training dynamics but cannot demonstrate that early attention caused the later role. No shared semantic meaning, predictor promotion, generalization or distinct radial advantage follows from this study.

After fixing the contrasts and before launch, we also inspected development-only head identities across the full archive for visualization. At step 32 the least-local second-layer head agreed with its final identity in 23 of 24 dot and 16 of 24 radial fits. No change to selection, contrasts or decision rules followed. The final two extreme-head costs were already available. The new middle-head costs and intermediate interventions were unseen.
