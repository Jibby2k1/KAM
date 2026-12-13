# Does a signed-training advantage survive a fixed count mixture?

Freeze these rules before opening mixture scores. This reuses an opened RFC panel and previously inspected component scores from xpiecefreshbudget-v1. Treat the experiment as a paired diagnostic of complementarity. A new source would be needed for independent confirmation.

## Fixed comparison

Use the local three-position width-192 fits at update 4,096, six starts 50411–50416 crossed with the same four orders for dot and radial. Pair signed training (SS-C) and clamped training (CC-C) under common clamped inference. Preserve each model's original development-only inverse temperature. Use the same 1,024 RFC windows and 150 targets per window with equal document weight. The count reference sees the 32,768 distinct training windows once, with context reset per window. Its half-count unigram backs off one- and two-token context estimates with pseudo-counts twice the observed continuation type count, using pure backoff for unseen contexts. Reuse the development temperature search over [0.5, 2] with endpoint checks and 12 bisections.

For each target, mix the normalized count distribution and one calibrated neural distribution with equal weights. Compute metrics after mixing probabilities. Freeze the weight and both temperatures. Use lower vocabulary index to break ties. The count arm is the same predictor across starts, orders and scorers. Sharing one count component makes the sign of each target probability difference invariant to mixing. Its log-score magnitude can change, so the mean advantage may shrink or reverse. Any blend gain uses additional inference machinery and says nothing about equal-cost training.

## Reproduction gate

Require verified replay before inference. Match all nine original training trace hashes, epoch permutations, training diagnostics and development diagnostics exactly. Compare four neural metrics per document with absolute tolerance 1e-10 and zero relative tolerance. Require exact count temperature and agreement on the four archived count means within 1e-10. Independently verify neural cell means against the archived local four-pass cells and count means against counts/scores.json. Require a shared count predictor, finite arrays, valid metric ranges and the document Jensen bound on mixture NLL. Halt on any failed check. No dropping cells or adjusting thresholds after inspection.

## Comparisons and uncertainty

For each scorer and each of calibrated NLL in nats per target, natural log rank and top-one accuracy as a fraction, estimate seven paired effects. Positive always favors the second named predictor for a direct comparison. Subtract second from first for losses and reverse for accuracy.

| Label | First | Second |
|---|---|---|
| neural | CC-C | SS-C |
| mixed | mixCC | mixSS |
| count-ss | count | mixSS |
| count-cc | count | mixCC |
| neural-ss | SS-C | mixSS |
| neural-cc | CC-C | mixCC |
| interaction | signed advantage after mixing minus signed advantage before mixing | positive means amplification |

Resample the paired starts, orders and RFC windows independently with replacement and take their Cartesian product with multiplicities. Use common draws across all arms, 50,000 replicates, PCG64 seed 50777. Draw int64 arrays in order of starts, orders, then documents in row-major order. Use two-sided linear percentile endpoints at 0.025/42 and 1−0.025/42. This Bonferroni family includes all 42 tests. The intervals are conditional on this corpus, training material and frozen component choices. Report all metrics and bounds, plus exponentiated mean NLL and mean reciprocal rank descriptively. Count duplicates contribute no independent model fits.

## Decision rules

A favorable primary decision requires strictly positive adjusted lower bounds for both NLL and log rank, mean NLL saving at least 0.001 nats per target, positive means on both metrics in every order and at least five common starts. Reverse signs and use upper bounds for harm. Otherwise unresolved. Apply the same criterion to the interaction. Call a top-one gain or loss separately only when its adjusted interval excludes zero in that direction, all order means agree and at least five starts agree. Top-one does not rescue a failed loss or rank criterion.

Signed advantage survives for a scorer if both neural and mixed pass favorably. Claim survival across scorers only if both qualify. A significant negative interaction implies attenuation even if survival passes. An unresolved mixed result does not prove the effect disappeared. A blend improves over both inputs only when its count and corresponding neural comparisons both pass. Require both scorers for a shared result, and both blends for a claim across training rules. Do not infer architectural superiority from a mixture improvement alone.
