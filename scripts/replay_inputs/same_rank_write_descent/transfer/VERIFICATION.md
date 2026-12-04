# When does a fixed-rank training step transfer to another family?

Take one fixed write basis \(B\), the common current coefficient map \(W=W_0+BA\), and ambient point gradients \(G_{\mathrm{train}},G_{\mathrm{test}}\) of the two family losses. Their Euclidean coefficient gradients are \(g=B^\top G_{\mathrm{train}}\) and \(h=B^\top G_{\mathrm{test}}\). Taking the ordinary training step \(A\mapsto A-\eta g\) induces an exact update \(\Delta W=-\eta BB^\top G_{\mathrm{train}}\). Its **linearized decrease in test loss** is

\[
-\langle G_{\mathrm{test}},\Delta W\rangle_F
  = \eta\langle h,g\rangle_F.
\]

The sign depends on the alignment of the projected gradients at this same map. Large projection energy for each family separately can coexist with zero or negative alignment. [Lean source](SameRankTransfer.lean) · [Parent descent proof](../formal/VERIFICATION.md)

## A sharp radius for a sufficient local transfer guarantee

Write \(\delta=\|h-g\|_F\). Cauchy–Schwarz yields

\[
\langle h,g\rangle_F
= \|g\|_F^2+\langle h-g,g\rangle_F
\ge \|g\|_F(\|g\|_F-\delta).
\]

For \(\eta>0\), a shift strictly smaller than \(\|g\|_F\) guarantees positive first-order transfer. The bound is sharp for every radius with \(g\ne0\). Choose \(h=(1-\delta/\|g\|_F)g\). At the radius boundary there is no strict guarantee, and beyond it a test gradient can oppose the train direction. This is a worst-case sufficient condition. Larger shifts can still preserve positive transfer when the actual dot product stays positive.

If the test loss has the declared one-segment quadratic upper remainder bound

\[
\ell(A+d)-\ell(A)\le \langle h,d\rangle_F+\tfrac L2\|d\|_F^2,
\qquad d=-\eta g,
\]

then the finite decrease satisfies

\[
\ell(A)-\ell(A-\eta g)
\ge \eta\|g\|_F^2\left(1-\frac{\delta}{\|g\|_F}-\frac{L\eta}{2}\right)
\quad (g\ne0).
\]

A sufficient finite step condition is \(\delta/\|g\|_F+L\eta/2<1\). A Lipschitz bound on the coefficient gradient along the segment is one way to establish the assumed remainder. The Lean theorem takes the remainder inequality as a premise. This is a certificate about one smooth loss step at one common pre-update map. Applying it across samples, hard-routing boundaries or native mixed-precision computations requires establishing the corresponding gradients and remainder separately. A held target derivative can diagnose alignment after an evaluation is frozen. Using it to choose the deployed write or basis would be a different experiment.

## What the 90° generated shift changes

In the separate generated commissioning, each row reads one of two coordinates, the fitted signal axes are orthogonal, and the original paired correction is diagonal in those axes in exact arithmetic. The diagonal survives each shared SGD step because the read covariance and the residual–read cross-moment are both diagonal in matching coordinates. At the held perturbation, the 90° rotation sends a read to the other input coordinate with its prescribed sign. The stock term is recomputed on that rotated read, while the residual target keeps its original axis. A fitted signal update therefore points along the other signal axis. Large marginal-residual rows also stay perpendicular to the fitted signal span. [Generated experiment](../generated_training/RESULT.md)

With \(e_i\) the stock prediction error on the rotated input and \(d_i\) the accumulated correction, \(\langle e_i,d_i\rangle=0\) in this exact construction. Expanding squared error gives

\[
\tfrac1{2n}\sum_i(\|e_i+d_i\|^2-\|e_i\|^2)
   = \tfrac1{2n}\sum_i\|d_i\|^2.
\]

A nonzero correction thus increases the rotated half squared error by its energy. The vanishing first-order term is the expansion at the **common stock reference**. Once the correction is nonzero, the shifted loss can have a nonzero derivative from the correction energy. This argument concerns the paired signal basis under the constructed shift. A generic random basis or a corpus shift need not make the linear term vanish row by row.

The post-hoc decomposition reproduced every scored generated family, arm, age and view within \(10^{-13}\), using the original fits. After 128 updates the trained paired basis earns **0.100820** from alignment and spends **0.050297** in correction energy on stable held pairings. It therefore reduces mean half squared error by **0.050523**. In the rotated view its alignment is below \(10^{-17}\) in absolute value for every fit mean and age. The correction energy accounts for the **0.050415** increase. [Exact aggregate](held-loss-decomposition.safe.json)

## Reproduction

Lean 4.23.0 with warnings treated as errors compiled the pinned parent and ten transfer statements. The exact Mathlib axiom audits list only `propext`, `Classical.choice`, and `Quot.sound`. [Axiom audit](lean-axioms.txt)

```sh
sh check.sh /path/to/cached/mathlib /path/to/lean-4.23.0/bin/lean
```

Recreate the original fit bundle using the linked generated experiment. From the parent directory of this note, run:

    PYTHONPATH=generated_training python -BWerror transfer/decompose_held_gain.py \
      --fit-dir "$FIT_DIR" \
      --exact-grade generated_training/grade-primary/generated-training.safe.json \
      --output "$NEW_AGGREGATE"
