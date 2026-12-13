# Does the first eighth of a training pass leave the stronger imprint?

A development probe showed that the order-specific differences between heads were largely aligned with their final values by update 128. Those runs changed the sample composition and order together. Now keep the examples fixed inside each period. Change only their order.

## Intervention

Use 12 new start and shuffle bundles, indexed 52901 through 52912. Each defines initial model weights, a random split of the 32,768 training windows, two permutations A and B of the first 4,096 windows, two permutations C and D of the remaining 28,672, and one common second pass over all windows. Hold the entire bundle fixed within start across dot and radial. Fit AC, AD, BC, BD for each. A paired L4 job runs both scorers for the same cell. The 96 fits make 48 jobs. Preserve original AdamW state, update schedule and batch size 32. Full batches change their membership under permutation. There is no reset when crossing a boundary. Use schedule.py for the exact PCG64 keys.

Reuse the three-layer width-192 local-prior training and original PNNL panel of 1,024 reports with 150 targets per report. At initialization and updates 32, 128, 512, 1024, 1536 and 2048, record development masses on eight fixed windows and suppress one head at a time by reallocating its attention to the latest three available positions. Keep the development temperature of the intact predictor fixed for its interventions. Measure loss and log rank. Check prefix replay up to 128 across suffix variants. Verify exact example coverage, distinct final parameter hashes within a start and scorer, input and receipt digests, and all job accounting.

## Decision

Follow STATS.md. The primary question asks whether changing the order of just the first 128 batches, compared with changing the next 896, produces larger final differences among heads in **both** remote attention and sensitivity of log loss to suppression, for both scorers in layer two. Keep the remaining comparisons secondary. Failure of this joint test does not establish equal effects. An early effect can arise from optimizer state, the higher initial learning rates, changed co-occurrences within batches or the early representation itself. This schedule cannot separate those causes.

The development and report sources are open and informed the hypothesis. The starts and shuffle bundles are new. No checkpoint selection, architecture promotion, claim about a universal critical period or inference about final model quality from this comparison. The full common second pass tests persistence. Distinct early vs late effects do not identify which order is preferable.
