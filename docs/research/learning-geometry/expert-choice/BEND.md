# When does a learned bend help?

Fit a line, keep its remaining errors e = target − prediction, and take one candidate hinge max(0,x−k). Subtract the hinge's fitted line on the training inputs to obtain h. This isolates what the hinge adds beyond an intercept and slope. Keep that transformation fixed on new inputs.

For example, at inputs −1, 0, 1 a target of 1, 0, 1 has best line 2/3. Its errors are (1,−2,1)/3. The residualized hinge at zero is (1,−2,1)/6. Adding twice that feature recovers all three targets. On the same inputs with flat targets 2/3 the identical update creates error from nothing.

## A transfer test for a fixed direction

Write c = Σ e h and v = Σ h² on training, with v positive. Adding t h to the prediction saves exactly

    2 t c − t² v = c²/v − (c − t v)²/v

in summed squared error. The best coefficient is c/v. A strict improvement is possible exactly when c is nonzero. A bend with no alignment to the remaining errors has no benefit along this direction, regardless of its expressivity.

Now measure d = Σ e h and w = Σ h² on a second sample. The frozen training coefficient improves the second sample precisely when

    2 c d v > c² w.

When c is nonzero and w is positive, the new optimal coefficient must have the same sign and more than half the magnitude of the training coefficient. Even correct direction can fail through overshoot.

[Six Lean results](BendFit.lean) · [Axiom check](BendFit.log). These verify the finite-sample loss algebra for supplied errors and features. The proof takes no position on how the line was fitted. It assumes neither independent samples nor a population distribution. It does not establish generalization or a cross-entropy guarantee for a decoder.
