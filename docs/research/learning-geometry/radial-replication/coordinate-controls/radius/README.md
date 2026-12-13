# What a radius-matched control preserves

**Both controls reach the same radius as erasure and keep the probe coordinate unchanged. Their average moves inward.** This matters because the earlier opposite-sign controls had zero mean movement.

In whitened coordinates write z = cu + q with u unit, q orthogonal to u and r = ‖q‖. Erasing the probe coordinate gives q. The earlier controls z ± cd, with d a unit vector orthogonal to u, had mean squared radius ‖z‖² + c². Erasure has squared radius ‖z‖² − c². Their difference is 2c².

## Exact constraints

For c ≠ 0 the control z − cd preserves the probe coordinate, moves distance |c|, and reaches radius r exactly when

    u · d = 0,     d · d = 1,     q · d = c.

Indeed the first two conditions force the edited squared radius to be r² + 2c(c − q · d). For a matched control ‖q − cd‖² = r² − c². Thus r < |c| is impossible.

If r ≥ |c| and r > 0, take a unit v perpendicular to both u and q. The two valid choices are

    d± = (c/r²) q ± √(1 − c²/r²) v.

Availability of v is an explicit hypothesis. In the strict interior, a one-dimensional complement of u alone would be insufficient. At r = |c| > 0 the width vanishes. Both signs give d = q/c and the edited state is cu. This boundary construction also works without v. For c = 0 all edits are zero and the necessity argument does not apply.

## Why the signs matter

The midpoint of the two edited states is z − (c²/r²)q. The sideways displacement cancels and the shared inward displacement survives. The two controls can therefore have a common first-order effect on a downstream reader. An average of their losses also need not equal the loss of their midpoint. Radius matching removes a geometric difference while leaving other differences in direction and potentially in data density.

## Scope and audit

[Lean](Radius.lean) proves thirteen finite real-coordinate results, including the exact constraints, construction, impossibility, boundary, sign collapse, midpoint and earlier squared-radius average. [Audit](audit.log) uses Lean 4.23.0 with warnings as errors and only propext, Classical.choice and Quot.sound. Reproduce with `lake env lean -DwarningAsError=true Radius.lean` with Mathlib v4.23.0.
