# Does scaling the whole gradient reproduce the early rolled-history benefit?

This diagnostic reuses the six starts 54901–54906 and four orders from xpiecehistorypersist-v1. That comparison found an early benefit from transferring the Adam moments of a donor whose token weights were displaced by one batch window. Its final pretraining test failed. Here we ask whether a single multiplier shared by every target can reproduce the early effect with no token-specific weighting.

Keep the same local CC network, both scorers, 32-window batches of 150 targets, frozen four-fold training-only count reference and AdamW settings. Each task trains four donors for 32 updates from identical initializations and minibatches. Recompute the detached posterior r = p / (p + c) on that donor's current state, with neural probability p and out-of-fold count probability c on the observed token.

| Donor | Multiplier of each token's ordinary gradient |
|---|---|
| ordinary | 1 |
| rolled | r from the previous window in the same batch, cyclically, same token position |
| batch | Arithmetic mean of all 4,800 r values on this donor's batch |
| constant | One number for all 32 batches, the mean of the batch donor's 32 training multipliers for this start, order and scorer |

The last arm is a retrospective training-only control. It uses the completed batch donor for its constant and cannot be implemented as a single online pass without an additional pilot. Its averaged applied weight matches the batch donor. Neither scalar is fitted to evaluation or development data. The batch arm recomputes its own weights along its trajectory, so its mean need not match the rolled arm after their first update.

Independently train an ordinary recipient through update 32 for every donor. Keep recipient parameters fixed while replacing both Adam moments including the probe, preserving hyperparameters and the step counter. Continue with ordinary gradients through 512. No count input to recipient updates. Require identical ordinary prefixes and an exact sham. Replay the original ordinary and rolled donor hashes, recipient parameter and optimizer hashes, endpoint weights, development temperatures and all sixteen score columns against the pinned parent receipts at updates 128 and 512. Stop on any mismatch. Evaluate on the previously opened 1,024 RFC documents with development-only calibration.

## Mechanism checks

Before clipping, uniform multiplication scales the logit gradient without turning it. Under an idealized clipping rule at norm one, scalar a > 0 produces a gradient with norm min(a‖g‖, 1). If both gradients saturate, clipping erases their scale difference. The implementation includes the library's 1e−6 denominator offset. A constant multiplier also scales ideal Adam first moments by a and second moments by a² along a fixed gradient stream. Cancelling these factors in a donor step does not make the transferred history irrelevant when ordinary gradients resume. Clipping, epsilon and altered optimization paths limit this argument.

For each donor update record posterior mean and population SD, applied mean and SD, logit gradient norm relative to ordinary CE and cosine against CE evaluated at that donor's state, model gradient norms before and after clipping, realized parameter displacement and norms of both updated model moment tensors. Exclude the auxiliary probe from these model norms. Logit metrics use float64 probabilities. Record clipping using the pre-clip norm plus 1e−6 greater than one. Mechanism summaries are descriptive. A scalar match would establish the sufficiency of that intervention for this diagnostic, without ruling out other pathways or showing universal equivalence of states.

Dispatch at most 24 paired jobs of one L4 each using the existing shared admission lock. Each pair contains dot and radial for one start/order. Accounts are uf-sps, uf-dsi and joel.harley. Exclude Bala. This is an exploratory check on opened fits and data. No new-source, final pretraining or architecture superiority claim.
