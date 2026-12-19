# Half a gradient can be almost a full step away from the midpoint

[Formal results](FirstStep.lean) · [Lean audit](audit.log)

**At the first update, averaging two loss gradients does not generally average their AdamW steps.** The statement below is about the first update at an identical starting state. It gives an exact upper bound and shows that it cannot be tightened uniformly.

## Why averaging changes under AdamW

Start two learners with the same parameters and zero moment histories. Give each scalar coordinate learning rate η > 0, numerical stabilizer ε > 0 and the same decoupled decay term w. With bias correction, the first moment equals the current gradient and the second moment equals its square. Write the movement for a scalar gradient g as

    d(g) = −η [g / (|g| + ε) + w].

The map g ↦ g/(|g|+ε) increases strictly. Consequently d((x+y)/2) lies strictly between d(x) and d(y) whenever x and y differ. The midpoint of that interval is (d(x)+d(y))/2. Any point strictly inside lies less than half the interval length from this midpoint.

Apply that coordinatewise and sum squared distances. For distinct gradient vectors X and Y, let N = d(X), M = d(Y), H = d((X+Y)/2). Then

    ‖H − (N+M)/2‖²  <  ‖(N−M)/2‖².

Define the midpoint error as the distance on the left divided by the distance on the right, before squaring. Zero is exact averaging. A value near one need not mean H resembles a single endpoint in all coordinates. H can be close to N in some coordinates and M in others.

## Why the bound is sharp

Choose a single coordinate x = −t and y = 3t, with t > 0. Then the midpoint gradient is t. The normalized midpoint error is exactly

    3t / (3t + 2ε).

At t = 100ε this equals 150/151, about 99.34%. As t grows, the bound approaches one. In the other direction, x = −y gives an exact midpoint by symmetry. The decay term and learning rate cancel in this comparison.

## Scope

The eight Lean statements prove strict monotonicity, the reversal from the update sign, the scalar and finite-vector bounds, the exact scalar construction and sharpness. The premise is the displayed real arithmetic update. This does not verify an optimizer implementation. Floating-point clipping, auxiliary gradient processing, nonzero optimizer histories, coordinate changes, and learning outcomes require separate checks. Later displacements need not satisfy this first-step bound.

This is an interpretation developed after inspecting training-only results for one paired start. It contributes no new statistical test. Run `bash proof.sh` with Lean 4.23.0 and the corresponding Mathlib on the import path.
