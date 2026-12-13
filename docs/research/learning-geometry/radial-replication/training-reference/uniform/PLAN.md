# Can confidence weighting alone cause failure?

Direct mixture training in the earlier RFC study seriously degraded prediction. Replace the entire training reference by a uniform predictor over the 2,046 tokens. This tests whether failure can occur without informative local counts. It does not test the difference in harm between the two studies or isolate the effect of gradient scale. This pilot reuses the opened RFC panel to ask whether changing the neural loss improves the deployed mixture over its frozen baseline. The result can justify a new-source replication only. The panel cannot supply independent confirmation.

## Objective and controls

For raw neural target probability p and fixed uniform probability c = 1/2046, the half-mixture loss is −log((p+c)/2). Its neural gradient equals p/(p+c) times the gradient of −log p. This factor is the posterior probability that the neural component generated the observed target under equal component priors. It depends on relative probabilities, so it need not favor tokens that are hard for both predictors.

* **Ordinary** reuses the original clamped CC-C neural training and deployment from xpiececountmix-v1.
* **Direct** multiplies each raw neural target NLL by its own detached p/(p+c) and averages over the same targets. The resulting gradient matches the uncalibrated mixture gradient. The weighted loss value itself need not equal mixture NLL.
* **Rolled** recomputes the weights from its own current model, then rolls them by one window (+1 along the batch axis) while retaining positions. This removes the target pairing while preserving each batch's weight distribution at the current parameters. The two trajectories can subsequently acquire different weight distributions. Batch neighbors may share structure.

Do not differentiate the multipliers, renormalize by their sum or adjust the learning rate. The rolled arm controls for position and weighting effects but cannot guarantee identical step sizes. All models use the same width-192 three-position local CC-C architecture, dot and radial scorers, starts 50411–50416 and four training orders. Preserve the original initialization, optimizer, schedule and four passes over the same 32,768 windows. Use only update 4,096 for the decisions.

## Cross-fitting and evaluation

For input parity, load the prior cross-fitted table but ignore all its entries in training, including probe measurements. Confirm invariance to perturbation and check the analytic uniform gradient. At evaluation deploy with the original real count table to measure downstream consequences. The primary mechanistic endpoint is neural-only harm versus both ordinary and rolled in both scorers under the same simultaneous thresholds. This would show that informative counts are unnecessary for this qualitative failure. Otherwise that mechanism is unresolved.

The unused table was built out of fold with four frozen document folds. Each fold excludes 4,096 training windows per source and uses the other three folds once. Reset context at window boundaries. Preserve the original half-count unigram smoothing and one- and two-token backoff with pseudo-counts twice the number of distinct continuations, falling back for unseen contexts. Cross-fitting prevents direct counting of the held training document in its own reference. It does not exclude similar text elsewhere.

At evaluation the count model uses all training windows once. Calibrate each neural component and the full count predictor separately on development data using the original temperature procedure. Report each neural model alone and mixed in probability space with the same calibrated count model at equal weights. No further temperature or mixture fitting. The raw uniform training objective differs from the calibrated full-count deployment objective. Evaluate whether the change helps empirically. All 1,024 RFC windows have 150 targets and equal weight. Break ties by lower token ID.

Verify fold hashes, independent out-of-fold target probabilities against sorted occurrences, common initial states, heads, schedules and starting scores. Require archived count and CC-C controls, identical deployed count scores, finite metrics, valid ranges and the Jensen bound on each document's mixture NLL. Check all archived count, CC-C and mixCC cell means within absolute 1e−10. Stop on a failed check. Report descriptive weight trajectories at the nine original checkpoints, with mean and population SD on the first 16 training windows from each source (4,800 targets). No selection on trajectories or held scores.

## Estimands and decisions

For each scorer and each deployment (mix, neural), test all three paired comparisons on calibrated NLL in nats per target, natural log rank and top-one accuracy as a fraction. Positive favors the second arm. Take first minus second for NLL and log rank and reverse for accuracy.

| Label | First | Second |
|---|---|---|
| ordinary-direct | ordinary | direct |
| rolled-direct | rolled | direct |
| ordinary-rolled | ordinary | rolled |

Use 50,000 common paired bootstrap draws from PCG64(51177), drawing int64 start indices, order indices, then document indices in row-major order with replacement. Use the Cartesian product of the three lists in each draw with multiplicities. Use linear percentile endpoints at 0.025/36 and 1−0.025/36 for a joint two-sided Bonferroni family of 36 tests. The intervals condition on the fixed training data, count folds, frozen choices and source. Report all tests, component scores, perplexity from mean NLL, top-one and reciprocal rank. The single count predictor contributes no extra independent fits.

A positive primary decision requires adjusted lower bounds above zero for NLL and log rank, mean NLL savings of at least 0.001 nats per target, positive means on both metrics in each order and at least five common starts. Reverse signs and use upper bounds for harm. Otherwise unresolved. Separately call an accuracy effect only with an adjusted interval excluding zero in that direction, every order mean and at least five start means agreeing. Accuracy cannot rescue a failed primary decision.

Report a secondary deployment win only if direct beats both ordinary and rolled on the deployed blend in both scorers. Claim neural-only improvement on this panel only if the same two comparisons pass separately under neural-only deployment in both scorers. A gain over ordinary alone cannot identify the value of target pairing. A gain over rolled alone cannot justify replacing the original model. No inference of equal training cost, an intrinsic radial advantage, or general pretraining improvement.
