# What would the same model do with a straight query map?

Start with q = Qx + b. Replace the learned query correction by a fitted affine map Wq + c. The result is a query projection of the original kind.

    q + Wq + c = (Q + WQ)x + (b + Wb + c).

The fitted map can mix a pair of coordinates or an entire head. Both can be absorbed by modifying the query rows without touching keys or values. The complete attention operation retains its softmax.

## Why this comparison survives a change of origin

Move a constant d from the correction into the query. A training point (q, y) becomes (q+d, y−d), where y is the correction. Use the same slope W and replace c by c−Wd−d. Every residual, including every training error, stays the same. Applying the opposite shift is an inverse, so it maps optimal fits to optimal fits. A full-rank design gives unique coefficients. The least-squares implementation checks conditioning and includes the intercept. Dropping that intercept could break the argument.

## The distinction between approximation and prediction

Suppose the fitted residual vector e is orthogonal to the change d in training predictions made by another affine fit. Then

    ‖e − d‖² = ‖e‖² + ‖d‖².

The normal equations give this orthogonality for all affine alternatives in the same family. Nothing in this identity requires smaller errors to improve next-token forecasts. Those errors could lie along directions that no key distinguishes or that later layers ignore.

[Lean proofs](Fold.lean) · [Axiom audit](Fold.log). The identities cover absorption, translation, residual preservation, the squared error decomposition and optimality given orthogonality. Full rank and the numerical normal equations are implementation checks.
