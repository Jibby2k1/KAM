# Archived logit-strength replay

The initial geometric replay finds a negative first-order term and a larger positive curvature term. Test the implied stronger prediction before proposing an update. If this is an overshoot, an intermediate fraction of the trained logit change should reduce archived loss compared with both zero and the full change.

Keep the final decoder, readout weights, lexical bank, and realized selector from the same frozen checkpoint. Interpolate only the vocabulary logits between untouched and adapter-adjusted logits at scales 0, 0.125, 0.25, 0.50 and 1. Include the adapter-only control. Use the same archived 16,384 targets per seed and all three paired seeds. At scale one require equality with the sealed intact NLL. At scale zero require equality with the prior decoder-context bypass, whose candidate package stays fixed. Record predicted log loss, native log loss and original-to-shifted vocabulary KL at all scales.

This post-hoc test diagnoses a fixed direction and selector on archived examples. It does not choose a new evaluation arm, a held checkpoint, a universal scale, or an improved pretraining claim. An independent train-only calibration and new test would be needed for a deployable scale.
