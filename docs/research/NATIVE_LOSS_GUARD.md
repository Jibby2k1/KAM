# Does a protected optimizer step help the standalone decoder?

[Joint support training](JOINT_SUPPORT_TRAINING.md) improves the active memory model on independent NSF articles. The [checkpoint crossover](JOINT_SUPPORT_CROSSOVER.md) locates the standalone decoder's regression in targets already available in copy memory. The one-step tests below ask whether that regression is visible in the native loss derivative on the fitting batch.

## A guard can be inactive while likelihood worsens elsewhere

In each trial we start from a locked decoder, replay its stored AdamW moments, and keep the head fixed. We compute a reduced empirical predictive metric in the span of the active Adam proposal and two native gradients. When the Adam proposal increases native copy-hit loss to first order, its metric-normal correction takes it to the zero-derivative boundary. Lean verifies that this correction is the nearest feasible direction under the local quadratic metric. Scalar and copy-miss controls get the same exact deployed-distribution KL budget on fitting text. [Lean proof](NativeLossGuard.lean) · [Axiom audit](native-loss-guard-axioms.txt)

The guard is inactive in all **24 trials**, with 12 at each of updates 8,192 and 12,288 across three seeds. On the fitting batches, the scaled Adam directions improve native copy-hit loss by **1.330** and **2.686** millinats per token, respectively. On separate archived development hosts, copy-hit gains are **−1.096** and **−0.174**. A non-increasing derivative on fitting text is therefore too weak a safeguard in this screen. Inactivity leaves the guard identical to scalar shrinkage.

![At both checkpoint ages, a scaled step improves fit copy-hit likelihood but loses on other hosts. Directly training on native copy hits shifts gains away from native misses.](../demo/native-guard-movement.png)

## Will a direction estimated from more hosts transfer?

We compare averaging the outcomes of four eight-host Adam proposals with computing one Adam proposal from the pooled gradients of all 32 fitting hosts. Both use the same evaluation targets and match exact deployed KL on the common fitting tape. The third direction changes the fitting objective to native copy-hit log loss and retains the original optimizer moments. Each checkpoint uses 7,468 archived development targets.

| Starting update | Direction | Active gain | Native copy-hit gain | Native copy-miss gain |
|---|---|---:|---:|---:|
| 8,192 | Mean of separate active steps | −0.022 | −1.101 | +2.176 |
| 8,192 | Pooled active gradients | −0.010 | −1.166 | +2.365 |
| 8,192 | Pooled native copy-hit objective | +0.134 | +2.168 | −5.275 |
| 12,288 | Mean of separate active steps | +0.161 | +0.141 | −0.029 |
| 12,288 | Pooled active gradients | +0.182 | +0.147 | +0.021 |
| 12,288 | Pooled native copy-hit objective | +0.058 | +2.678 | −4.486 |

Gains are millinats per target in the named group. Pooling barely moves the active objective's result. Direct copy-hit supervision improves those predictions at both starts and costs likelihood on copy misses. These descriptive one-step comparisons use previously opened development text. They leave sustained training and independent transfer open. [Per-seed results and job receipts](NATIVE_GUARD_RESULTS.json)

In a fixed quadratic metric, the energy of a pooled perturbation is the scaled sum of its pairwise inner products. Orthogonal errors eliminate the cross terms. The Lean result verifies this identity for vectors with a fixed bilinear form. Adam applies a nonlinear preconditioner after the gradient is pooled in this experiment, and the data do not establish orthogonality or independence across hosts. [Pooling geometry proof](PooledPredictiveGeometry.lean) · [Axiom audit](pooled-predictive-geometry-axioms.txt)

The subsequent 512-update screen finds the same native-versus-active tradeoff for copy-hit credit. Uniform credit improves standalone likelihood with a much smaller active change on archived development. [Matched native-credit training](NATIVE_CREDIT_TRAINING.md)
