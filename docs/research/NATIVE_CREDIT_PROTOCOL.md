# Does teaching memory membership improve the decoder after removing the reader?

## Scope and fixed factors

An opened-data mechanistic follow-up. Do not open SRON or any unscored publisher. Use seeds 1101, 1102, 1103 from the same conditional-retention decoder at 8704, with the archived AdamW state. Replay the same 128 ordered batches, 124,154 labels. Measure at 0, 8, 32, 128 updates. Evaluate the same 64 FineWeb-Edu development hosts as before, disjoint from the ordered fitting hosts. APNIC and DataCite are opened out-of-domain checks at the endpoint, paired by publication date. Use a separate fixed first eight previously excluded fitting rows for Taylor probes only. Those rows are from the historical fitting set. No selection.

Use identical ordered inputs, model, token exposures, body learning rate 0.00003, clip 1, AdamW settings and RTX device class. For each seed, pair two arms per device. Verify the native and stopped trajectories against published age-specific hashes of parameters and optimizer moments. Hold the earlier full six-weight head at the corresponding age for every decoder, with the original stock membership and outside distribution. The head was trained on the baseline trajectory, so this is a locked compatibility check. The primary measure is native normalized token NLL with **both** memory and the probe removed.

## Interventions

Every arm minimizes native token cross-entropy. Let S be the visible set, m the probability assigned by the native prediction, H the observed hit and B the binary log loss. The residual probe takes logit(m) with stopped gradients plus a zero-initialized affine read of the last normalized decoder state. Its AdamW uses lr 0.001, betas 0.9 and 0.999, no weight decay, clip 1. Add one unit of the specified loss. The probe never participates at evaluation of native or combined predictions.

1. Native has no additional loss.
2. Stopped trains the probe on H with detached hidden features. It must exactly recover native decoder and moment hashes.
3. Shared trains the same probe on H with live hidden features.
4. Shuffled trains it with live features on a cyclic reassignment of H inside each minibatch, preserving counts per native-mass decile and power-of-two support-size bin. Report the fraction of labels changed. Assignment is deterministic within current bins. The bins can drift after trajectories diverge.
5. Event adds B(m,H) directly, doubling the event weight in ordinary NLL.
6. Conditional adds ordinary NLL minus B(m,H), doubling within-class token weight. These last two controls change weighting without introducing new information.

The three probe arms match each other in parameter count, forward computation and update count. All arms use the same decoder and fixed inference budget. The comparison does not equalize backward FLOPs or gradient norms. At empty or full support the event is deterministic and contributes zero, including in the probe.

## Mechanism

Record the cosine of the event and conditional gradients on a fixed probe batch and their inner product under the pre-step Adam second-moment metric. On the same batch compare virtual ordinary and auxiliary AdamW steps from identical moments, with usual clipping, without committing either. Evaluate the native NLL difference on a separate reserved batch. Compare exact change with the first-order prediction from its gradient at the current parameters. Log head norm, train loss and clipping diagnostics. These are local diagnostics, with no claim about asymptotic convergence.

## Decision

Promote shared supervision to a new-source test only if its standalone gain over native and shuffled is at least 0.0005 nats per target in each seed on FineWeb-Edu and the lower endpoints of both paired 95% host intervals are positive. Also require mean combined loss and mean native miss loss to increase by at most 0.001 nats per relevant token versus native training on that panel, and a positive mean standalone gain over native on both opened publishers. Call the learned interface better than reweighting only if it additionally beats both direct controls on FineWeb-Edu under the same primary margins. Never choose another arm or checkpoint as a confirmatory winner here. Bootstrap 4,000 times with seed 615719, pairing all three seeds and all arms within host or date and weighting by token count. Interpret intervals conditionally on the fitted seeds. Require a full decomposition into observed binary and conditional terms and identical counts for all interventions. Preserve failures.
