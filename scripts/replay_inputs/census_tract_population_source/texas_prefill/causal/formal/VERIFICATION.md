# What the four source-row interventions identify

At a fixed cut, index the target row bank by the first bit and the remaining context by the second. Zero denotes host values and one denotes donor values. Let \(m_{ij}\) be the resulting donor-minus-host answer margin. The two context-specific row effects are \(d_0=m_{10}-m_{00}\) and \(d_1=m_{11}-m_{01}\). Their mean \(d=(d_0+d_1)/2\) is the row main effect and \(J=d_1-d_0\) is the interaction.

The clean original difference \(m_{11}-m_{00}\) equals the sum of the row and context main effects. The smaller of the two row effects satisfies the sharper identity

\[
\min(d_0,d_1)=d-\tfrac12|J|.
\]

Both effects support the donor direction exactly when \(d>|J|/2\). A positive average can hide a reversed effect on one context. For example, \(m_{00}=-2,m_{10}=-3,m_{01}=-4,m_{11}=2\) gives clean ends with the expected signs and average row effect \(2.5\). Giving the donor row to the host makes the host prefer its own answer more strongly. The same donor row moves the donor context strongly in the intended direction.

With both clean signs verified, successful directional switching on both crossed cells implies both conditional effects are positive. The converse requires checking the four signs. The strict A/B/C grade also checks against the third option and the full-vocabulary first token. This algebra makes no assumption about how the states were produced, and it provides no localization result before actual interventions. [Causal study design](../EXPERIMENT_DESIGN.md)

Lean 4.23.0 compiles five statements with warnings treated as errors. The axiom audit reports only the standard Mathlib axioms. [Source](RowCrossing.lean) · [Axiom audit](lean-axioms.txt)

    sh check.sh /path/to/cached/mathlib /path/to/lean-4.23.0/bin/lean
