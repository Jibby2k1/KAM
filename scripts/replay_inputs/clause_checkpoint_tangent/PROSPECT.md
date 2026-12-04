# Does learned factorization favor the known covariance direction?

The earlier generated clause study held the effective 4×4 matcher class fixed. Trainable factors learned earlier than a frozen dictionary or a direct matrix under their tested AdamW updates. This checkpoint-only diagnostic asks whether the realized models favor the known teacher in their local parameter-to-matcher geometry. The training exposure, labels and checkpoints are unchanged. No evaluation or diagnostic example, fitted optimizer state, or held artifact is needed.

## Registered checkpoint and statistic

Authenticate both independently retained parameterization main-fit archives against the main fit lock SHA-256 517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde. Authenticate the pinned parameterization runner, parent generator and selected-rates receipt. Use all 12 fixed fits 731531–731542. Use the frozen generator's unit left and right directions with unit matrix teacher T equal to their outer product. Analyze initialization and the four distinct-label budgets 128, 512, 2,048 and 8,192 for the full, frozen and direct models at the independently chosen 0.045 rate. The common 0.015 rate is descriptive.

Write the effective matcher as M = Σⱼ wⱼ ℓⱼ rⱼᵀ. The tangent operator K = JJᵀ sends an effective-matrix gradient to its infinitesimal Euclidean parameter-gradient pushforward. Its three terms, evaluated on a matrix H, are

    K(H) = Σⱼ [(ℓⱼᵀHrⱼ)ℓⱼrⱼᵀ + wⱼ² H rⱼrⱼᵀ + wⱼ² ℓⱼℓⱼᵀ H].

The frozen-factor arm contains only the first term. The direct matrix has K = I. Use binary64 arithmetic with a row-major common effective basis. Compute teacher enrichment E = <T, K(T)> / (trace(K)/16), where isotropic response means E=1. The primary is the mean of 12 same-seed full-minus-frozen E differences at 512 labels and 0.045. Screen positive if the mean is at least +0.25 and at least 10 of 12 matched fits are strictly positive. Report a descriptive two-sided 95% percentile interval from 20,000 resamples of the 12 fixed seed pairs, PCG64 seed 739561. The interval does not determine the screen and does not quantify generalization to unseen experiments.

Report the exact same-coordinate decomposition along full readout only versus frozen, and full all-parameter tangent versus its own readout only. Report their paired sum closure. These paths separate change in the readout basis from the local availability of updates to factors at the current parameters. Include readout/left/right trace, teacher quadratic response, positive-eigenvalue count, entropy-based effective rank, projected trace for teacher / left-only / right-only / neither direction, and normalized teacher-to-complement leakage. All trace units are squared effective coefficient displacement per squared unit Euclidean parameter step. Enrichment, trace fractions and leakage are dimensionless. Zero operators have zero trace and no normalized geometry.

## Independent controls and scope

Before reading weights, compare the analytic operator with a generated FP64 autodiff Jacobian, check direct identity and exact full/frozen initialization parity, and verify rotation and reciprocal factor-rescaling controls. Joint orthogonal feature-basis transformations preserve the scalar geometry diagnostics. Reciprocal factor rescaling preserves M and the readout term, and can change the full parameter tangent. Report this coordinate dependence. Abort on nonfinite or malformed tensors, matrix asymmetry beyond numerical roundoff, failed decomposition, or mismatch of retained file commitments. Analyze each retained archive separately and compare the aggregate bytes. Export scalar and fixed-fit summaries only.

This is Euclidean infinitesimal update geometry at stored factor coordinates. It does not recover AdamW's state-dependent step, establish that a tangent property caused the early accuracy difference, or test transfer.
