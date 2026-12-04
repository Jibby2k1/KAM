# A growing normalization scale can compress a linear write

For an idealized final readout, write the gold logit as \(a_t/\sigma_t\), where \(a_t\) is the output head projection of the gain-weighted residual and \(\sigma_t\) is its RMS denominator. The stock-anchored split used in the registered diagnostic is

\[
\frac{a_t}{\sigma_t}-\frac{a_0}{\sigma_0}
=\frac{a_t-a_0}{\sigma_0}
  +a_t(\sigma_t^{-1}-\sigma_0^{-1}).
\]

It assigns the change of the numerator at the stock reciprocal scale to the first term. The second term uses the changed numerator. A symmetric split gives half of the interaction \((a_t-a_0)(\sigma_t^{-1}-\sigma_0^{-1})\) to each term. Both explain the same total. The sizes of the component contributions can differ, so any numerical attribution should name the chosen split. [Registered native diagnostic](../PROSPECT.md)

## An orthogonal affine write

Suppose the readout residual moves on a straight line \(h_t=h_0+t d\) with \(h_0\cdot d=0\). Its squared RMS including the positive offset is \(s+qt^2\), with \(s>0\) at stock and \(q>0\) along the edit. Its gold-logit numerator is \(a+bt\). The two-sided response is exactly

\[
\tfrac12\left(\frac{a+bt}{\sqrt{s+qt^2}}-\frac{a-bt}{\sqrt{s+qt^2}}\right)
=\frac{bt}{\sqrt{s+qt^2}}.
\]

At \(b>0\) the response per unit dose is strictly below \(b/\sqrt{s}\) for every nonzero dose. It decreases further with the squared size. For \(s=q=b=1\) and \(t=1\), the normalized response is \(1/\sqrt2\), or 70.71% of the local prediction. The numerator still moves linearly. This example establishes a mechanism that can contribute to attenuation. The actual reader's residual may bend before normalization, and finite-precision rounding carries a separate contribution in the registered replay.

Lean 4.23.0 verifies the exact decompositions and the two strict inequalities in the orthogonal model. [Lean source](NormReadout.lean) · [Axiom audit](lean-axioms.txt)

    sh check.sh /path/to/cached/mathlib /path/to/lean-4.23.0/bin/lean
