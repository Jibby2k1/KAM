# E411 · Decay in an anchored head changes the effective intercept

E408 measures a moving center using an independent bias coordinate b = c + (W−W₀)μ, where μ is fixed during the current step. The optimizer applies the same scalar decoupled AdamW decay multiplier a = 1 − learning rate × weight decay to W and b. After undoing that coordinate change, the effective intercept is multiplied by a and also receives (1−a)W₀μ. This term comes from anchoring the new coordinate at the initial weights. Carrying the exact mixed Adam moments does not remove it.

The inherited values 0.003 and 0.01 give a forcing coefficient of 0.00003 per step. Over 240 steps, the decay-only recurrence has maximum absolute accumulated bias 0.0071742493 times the largest absolute initial-weight projection along that path. A constant signed projection attains the coefficient. Subsequent gradients, center estimates and model states can change. The recurrence bound does not give a bound on their training or held loss effects.

A future optimizer comparison can hold physical weight decay fixed by subtracting the extra term in the centered bias update before decoding, or by applying decay directly in the effective coordinates. Match the floating-point storage order and check the resulting tensors separately. The six Lean statements verify the exact algebra, its compensation and the sharp decay-only bound. The independent fixture checks 243 exact scalar updates and 2,157 exact history prefixes. [Axiom report](lean-audit.txt) · [Exact arithmetic receipt](exact-fixture.safe.json) · [Preconditioner control](../affine_preconditioner_congruence_lean/README.md)

Run check.sh with the pinned Mathlib v4.23.0 checkout and Lean 4.23.0 executable. The optional third argument is a Python executable.
