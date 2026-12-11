# Does a native-loss constraint change the Fisher update?

We asked whether the optimizer could improve deployed next-token loss while explicitly protecting the same model's memory-off prediction. A local guard constrains the first-order change in labeled native loss to be nonpositive. We compared the guarded direction with active Fisher, two-view Fisher, equal-trace isotropic damping and the original AdamW proposal. Each direction used the same measured fitting memory-on KL. [Earlier two-view experiment](TWO_VIEW_FISHER_REPLAY.md)

The geometric problem is a ball in whitened Fisher coordinates cut by a half-plane. If the unconstrained direction is feasible, the optimum is unchanged. When it violates the constraint, projecting onto the boundary preserves the tangential part of the descent direction. The magnitude retained at fixed radius is the sine of the angle between the active gradient and the constraint normal. Lean verifies the exact binding optimum in the plane and the squared retained-gain identity. [Lean proof](LossGuardedKL.lean) · [Axiom audit](loss-guarded-kl-lean.txt)

On four fitting batches per seed, the native guard was inactive in every seed. It was also inactive when estimated from either half of those batches. As a result, the original Fisher direction and the guarded Fisher direction had identical predictions, fitted movement and monitor losses. The label-shifted sham bound in all three seeds and retained 98.7%, 96.9% and 94.5% of local first-order active descent. It produced lower average accuracy gains than the unmodified direction in each seed.

| Development gain from the original checkpoint | Seed 1101 | Seed 1102 | Seed 1103 |
| --- | ---: | ---: | ---: |
| KL-matched AdamW, memory on | +0.276 | −0.178 | +0.342 |
| Active or guarded Fisher, memory on | +0.462 | +0.728 | +1.331 |
| KL-matched AdamW, memory off | +0.054 | −0.063 | +0.103 |
| Active or guarded Fisher, memory off | +0.077 | +0.293 | +0.497 |

Gains are millinats per target on the same 3,822 monitor targets from 32 opened hosts. The archived comparison directions reproduce exactly. The guard fails the advancement rule because it leaves the active Fisher direction unchanged. This one-step result concerns the pooled native loss in the tested nine-dimensional subspace. A native loss for a particular class of targets could give a different constraint. [Measured moves, binding checks and batch slopes](LOSS_GUARDED_FISHER_RESULTS.json)
