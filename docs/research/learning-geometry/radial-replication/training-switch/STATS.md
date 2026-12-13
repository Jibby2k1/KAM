# Which training segment carries the cost of direct weighting?

This diagnostic reuses the opened RFC panel. The first 32 updates were chosen after examining earlier trajectories. Interpret all conclusions conditionally on this choice. O denotes ordinary training and D denotes direct responsibility weighting. The first letter governs updates 1–32 and the second governs updates 33–4,096. Use the frozen final endpoint, both dot and radial scorers, the calibrated neural model and its equal probability blend with the calibrated count model. Use six matched starts (50411–50416), four orders and 1,024 RFC documents of 150 targets each. Analyse only verified, complete replay arrays. No checkpoint selection or decision based on probe weights.

## Registered effects

Use three costs, calibrated NLL in nats per target, natural log rank and negative top-one accuracy as a fraction. Therefore **positive means higher cost**, including lower accuracy. This reverses the sign convention used for gains in the earlier weighting study. Report actual top-one accuracy, reciprocal rank, perplexity from mean NLL and the two losses for all nine variants. The identical count predictor is descriptive only.

| Label | Paired difference in cost | Interpretation |
|---|---|---|
| DO-OO | DO − OO | Early direct cost after ordinary continuation |
| DD-OD | DD − OD | Early direct cost after direct continuation |
| OD-OO | OD − OO | Later direct cost after ordinary initialization |
| DD-DO | DD − DO | Later direct cost after direct initialization |
| interaction | DD − OD − DO + OO | Change in early direct cost with direct continuation, equivalently change in later cost with direct initialization |

For loss and log rank subtract in the order shown. For accuracy reverse all signs. The effects are computed within the same start, order, document, scorer and deployment before averaging. Positive interaction means the cost of combining the two segments exceeds the sum of the two isolated costs. Negative interaction means subadditivity. The segments have different lengths and learning-rate histories. These are schedule effects, without identification of a per-update vulnerability or a unique optimization mechanism.

## Uncertainty and interpretation

Use the same paired Cartesian bootstrap as xpieceresponsibility-v1. Draw 50,000 int64 resamples with replacement using PCG64(51177), all starts first, all orders next and then documents in row-major order. Cross all sampled lists with multiplicity and use the same indices for every arm. Apply linear percentile bounds at 0.025/60 and 1−0.025/60 jointly over 5 effects × 2 deployments × 2 scorers × 3 metrics. The intervals are nominal and conditional on the training corpus, choices and opened source. These 24 fits per scorer share starts and orders.

A positive decision requires adjusted lower bounds above zero for both NLL and log rank, a mean NLL effect of at least 0.001 nats per target, positive means for both metrics in each order and at least five common starts. Reverse for a negative decision using upper bounds. Apply the same rule to the interaction. Otherwise unresolved. Report an accuracy cost separately only when the adjusted interval excludes zero and every order and at least five starts agree in sign. Accuracy cannot determine a primary decision.

Report the four simple effects individually. Claim early harm across continuations only if DO-OO and DD-OD pass positively. Claim late harm across initializations only if OD-OO and DD-DO pass positively. Require the direct interaction test before attributing a change to the other segment. Require both scorers for shared statements and separate decisions for each deployment. An unresolved DO-OO does not demonstrate recovery, equivalence or an unaffected early phase. These descriptive diagnostics cannot promote a schedule or establish independent transfer.
