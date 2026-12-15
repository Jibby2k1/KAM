# A hint that leaves ranks alone can change what is learned

Let u and v be the conditional probability vectors for new and repeated tokens at a fixed prefix. Extend each by zero outside its group. Changing the probability of a new token from a to b changes the prediction by

    [b u + (1−b)v] − [a u + (1−a)v] = (b−a)(u−v).

Within each group the ratios stay fixed. Since the score gradient of cross entropy is prediction minus target, the same vector is the change in gradient for a fixed target. This applies to the decoder gradient at identical logits with the reader shift treated as independent of the decoder.

**Which directions can see the signal?** A perturbation d of the scores sees a gradient difference of (b−a)(Eᵤ d − Eᵥ d). Equal group means make this zero, including any perturbation centered within both groups. This gives a test for a particular parameter direction by choosing d to be its induced change in logits.

**Why can the preferred token change later?** A gradient step in unconstrained score coordinates multiplies the gradient change by −η. In the new group, the larger conditional probability therefore gets the more negative change if b exceeds a. For example, suppose u assigns 0.8 and 0.2 to two tokens. A move from a = 0.4 to b = 0.5 changes the gradient by 0.08 and 0.02. At step size 0.1 their logit gap shrinks by 0.006 relative to taking the unmodified step. This holds even though the hint added the same score to both.

This example does not establish a rank flip. A shared neural decoder maps a parameter change back through its Jacobian and Adam rescales coordinates. Distinct training trajectories also see different base logits. Neither effect is captured by this one-step calculation.

[Lean proof](Signal.lean) · [Axiom audit](Signal.log). The checked statements cover the mixture difference paired with a direction, its zero case, the squared norm identity along the difference, and strict ordering of the two increments. The softmax gradient interpretation assumes standard cross entropy. No model generalization theorem is implied.

[Autograd check](autograd.py) · [Numerical residuals](numeric.log). Across 384 synthetic prefixes with vocabulary sizes 3, 11 and 2,046, the maximum absolute disagreement with double-precision cross-entropy gradients and the maximum absolute pairing with a group-centered perturbation were both below 4 × 10⁻¹⁶.
