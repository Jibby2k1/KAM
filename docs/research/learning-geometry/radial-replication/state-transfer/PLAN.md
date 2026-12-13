# Can layer-one states transfer the gain from training layer two?

An exploratory effect on 32 fixed probe states suggested that training layer two with signed weights alters layer one. Test whether the resulting states suffice to improve predictions when the decoder downstream is held fixed. This is a diagnostic on previously evaluated PNNL reports. No fresh-source or causal mediation claim.

Replay the 96 CC fits and 96 CS fits from the width and layer studies (96 matched pairs total). Match six starts, four orders, widths 192 and 384, dot and radial heads. C restricts effective current-token attention weights to be nonnegative. S permits negative weights. Both models use C for both layers at evaluation. Hold each recipient's clamp-only development temperature fixed for every intervention. Verify identical input windows, schedules, training traces, baseline scores and exact self-restoration before analysis.

For each recipient, substitute the donor's layer-one output on the same causal prefix before adding the recipient's flag. Use all positions, preserving sequence order. Compare with leaving it intact and adding either of two opposite quarter-turn rotations of donor minus own. The two perturbations have the same length as the transplant, are orthogonal to the displacement and average to zero. They test directional specificity, not generic interchangeability across runs. Controls cannot rule out mismatched feature bases.

Write L_AB for the loss of recipient A with upstream states B, using C for CC and S for CS. For loss and log rank measure
- total L_CC − L_SS
- insertion L_CC − L_CS
- removal L_SC − L_SS
- specificity, average rotated CC cost minus L_CS
- upstream contribution, half the sum of insertion and removal
- interaction, insertion minus removal.

Average upstream plus average downstream equals total by algebra. Cancellation between insertion harm and removal harm can give a small upstream average even when both swaps are damaging. Report both arms separately and the reciprocal shams. Do not identify a mediation fraction from the average.

For each width and scorer use 50,000 paired product bootstrap draws over starts, orders and 1,024 reports. PCG64 50577 draws int64 starts first, then orders and documents. Bonferroni two-sided intervals across 48 tests. Require positive lower bounds on loss and log rank, positive means for both metrics in all orders and at least five common starts, and ≥0.001 nats per target mean loss saving. Reverse for harm. Otherwise unresolved. A portable improvement requires positive total, insertion, specificity and removal. Require all four model settings for a shared result. If insertion harms while removal harms, report evidence for incompatibility, without assigning it uniquely to joint adaptation or coordinate mismatch.
