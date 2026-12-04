# A training step can help the loss and move away from the teacher

At one fixed checkpoint, let \(J\) send a small parameter change to its effective matcher change. Let \(T\) be the teacher direction, \(g\) be the current training gradient and \(p=J^\mathsf{T}T\). A positive diagonal update has first-order teacher progress \(\sum_i d_i c_i\), where \(c_i=-p_i g_i\).

If every coordinate scale lies in \([m,M]\), let \(P\) be the sum of the positive \(c_i\) and \(N\) the absolute sum of the negative \(c_i\). The exact minimal and maximal progress are

\[
mP-MN \quad\text{and}\quad MP-mN.
\]

To minimize progress, give helpful coordinates the smaller scale and harmful coordinates the larger scale. The opposite assignment attains the maximum. Thus progress is strictly positive for every allowed diagonal exactly when \(mP>MN\). If an independent additive term can have teacher projection anywhere in \([-\varepsilon,\varepsilon]\), the sharp condition is \(mP-MN>\varepsilon\).

When \(m>0\) and \(g\) is nonzero, the same diagonal step decreases the training loss to first order, since its loss slope is \(-\sum_i d_i g_i^2\). Take \(g=(1,1)\) and \(p=(-2,1)\). Scales \((1,1)\) and \((1,3)\) give teacher progress \(1\) and \(-1\), alongside training-loss slopes \(-2\) and \(-4\). These are exact first-order statements in a fixed parameter chart with the current gradient. Applying the certificate to AdamW steps requires a bound on the contribution of momentum, decay and finite-step movement.

Lean 4.23.0 with Mathlib v4.23.0 compiled all nine statements with warnings treated as errors. The saved audit lists only propext, Classical.choice and Quot.sound. Pass the Mathlib checkout and Lean executable to check.sh to reproduce the audit. [Lean file](TeacherDiagonalGradient.lean) · [Axiom audit](lean-axioms.txt)
