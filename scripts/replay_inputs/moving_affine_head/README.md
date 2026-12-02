# E408 · Move the center while training an affine readout

Fit zero center, initial mean, moving minibatch mean and an orthogonal shift placebo with its magnitude yoked to the moving arm. There are five paired fresh seeds for each architecture, 240 training updates and 192 independent generated held episodes per seed. All four branches have the exact same initial logits and affine capacity. The FP64 moment transport tracks an additional intercept-slope mixed moment. [Registered contrasts](stage-v1/PROSPECTIVE_E408.md) · [Independent transport fixture](stage-v1/fixture-head-moments.safe.json)

At update 239 all **10** moving-center states exceed the −0.95 factor-gradient cosine threshold. All **30** zero, fixed and placebo states remain at or below it. Holding the center current changes the gradient geometry through the training trajectory. No comparison clears the joint held criterion for loss on both factors.

| Moving center versus zero | Factor 1 loss reduction [95% interval] | Factor 2 loss reduction [95% interval] | Late prediction nMSE harm, one-sided upper |
| --- | ---: | ---: | ---: |
| K4 bank | −0.0343 [−0.2330, +0.1424] | +0.0422 [−0.1440, +0.2603] | +0.00107 |
| Widened dot | −0.0991 [−0.3194, +0.0773] | +0.1181 [−0.0778, +0.3784] | +0.01121 |

The registered causal harm limit is +0.01. Dot also misses that limit versus zero. All other comparisons and roundoff audits appear in the receipts. E411 shows that decaying the anchored coordinates can change the effective intercept. The experiment therefore bundles that regularizer with the centered diagonal optimizer. E410 supplies an invariant reference for a follow-up that matches effective decay and floating-point storage. These results concern generated factors under the registered objective. [Bank aggregate](K4-adaptive.safe.json) · [Dot aggregate](T1-adaptive.safe.json) · [Invariant control](../affine_preconditioner_congruence_lean/README.md) · [Effective decay proof](../affine_head_decay_lean/README.md)
