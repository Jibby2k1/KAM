# When a protected training direction transfers to an unseen witness

Let \(g\) be the removed-witness gradient on a new article at the frozen starting model. Write \(g=g_N+g_\perp\), where \(g_N\) is its projection into the nuisance space of basis removed-view gradients. For an ideal unit direction \(d\) orthogonal to that space, the new first-order slope has absolute value at most \(\|g_\perp\|\). This specializes the exact inner-product estimate from the fixed-read analysis to a local covector. The covered part can be large while the slope stays small. The uncovered part must be assessed on new articles. [Exact fixed-read analysis](../../../../projected_read_drift/README.md)

The model applies represented weight words. Write the actual displacement as \(rd+e\), where \(e\) is the difference from the ideal displacement and \(r\ge 0\). Cauchy–Schwarz gives
\[
   |\langle g,rd+e\rangle|
   \le r\|g_\perp\|\|d\|+\|g\|\|e\|.
\]
The first term measures transfer of the nuisance span. The second measures representation error. Both are separate from the error of approximating the finite loss change by its linearization.

For one article view, write its plus and minus losses as \(L_+=L_0+s+\epsilon_+\) and \(L_-=L_0-s+\epsilon_-\), where \(s\) is the ideal signed directional increment. The error of the centered gain \((L_--L_+)/2\) relative to \(-s\) is at most \((|\epsilon_+|+|\epsilon_-|)/2\). This holds with separately supplied error bounds for the two arms and can include both rounding and finite model departures. The symmetric example \(L_-=L_+=L_0+c\) with \(c>0\) gives zero centered gain while both arms change the loss. The registered experiment measures mean absolute removed-view disturbance separately for this reason. It also reports the forward KL from the stock predictive distribution. [Fixed-dose evaluation](../EVALUATION_PROSPECT.md)

The proofs check exact real inequalities and use supplied remainders. Bounds on native curvature, changes across top-four route boundaries, and protection on new articles require measurements or further assumptions.

## Verification

Lean 4.23.0 and Mathlib v4.23.0 check the three public results with warnings treated as errors. Only `propext`, `Classical.choice` and `Quot.sound` appear in the printed audit. [Lean source](RemovedWitnessTransfer.lean) · [Axiom audit](lean-axioms.txt)
