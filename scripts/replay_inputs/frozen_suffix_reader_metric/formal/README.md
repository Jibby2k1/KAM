# First-order capacity of a frozen reader in a write subspace

At a fixed reader state, let \(g\) be the gradient of a scalar score with respect to the write. A small write \(u\) predicts a first-order change \(\langle g,u\rangle\). Restrict the allowed writes to a real linear subspace \(S\) and let \(p\) be the orthogonal projection of \(g\) into \(S\). The derivative along every allowed write depends only on \(p\). [Lean source](ReaderValueCapacity.lean)

For an ordinary norm budget \(r\ge0\), the sharp ideal optimum is

\[
\max_{u\in S,\ \|u\|\le r}\langle g,u\rangle=r\|p\|.
\]

When \(p\ne0\), the maximizing write \(r p/\|p\|\) points along the projected gradient. When \(p=0\), every allowed first-order effect is zero. The proof assumes the projection is given by \(p\in S\) and \(g-p\perp S\). In a finite bank the Euclidean projection exists. With \(n\) rows and a row RMS budget \(d=\|u\|_F/\sqrt n\), the corresponding ideal maximum is \(d\sqrt n\,\|p\|_F\). This is a best case over the entire norm ball in \(S\). Tied row coefficients, a fixed donor ray, bounded coordinate changes, or a discrete set of realizable writes can make the attainable maximum smaller.

For nonzero \(g,p,u\) and \(u\in S\), normalized signed gain has two factors.

\[
\frac{\langle g,u\rangle}{\|g\|\|u\|}
=\frac{\|p\|}{\|g\|}\;\frac{\langle p,u\rangle}{\|p\|\|u\|}.
\]

The first factor is the fraction of reader gradient norm accessible to the ideal subspace. The squared ratio is the fraction of squared gradient norm, by \(\|g\|^2=\|p\|^2+\|g-p\|^2\). The second factor is the signed cosine of the actual direction with the projected gradient. It can be negative even when the subspace has large capacity. If \(g=0\), \(p=0\), or \(u=0\), use the unnormalized slope, which is zero for allowed writes in those cases, and leave the inapplicable ratio undefined.

## Applying the projection to a represented adapter write

For a bank gradient \(G\in\mathbb R^{n\times d_{\mathrm{model}}}\), the ideal adapter write subspace permits each row to lie in the image of the same registered up projection. If the stored weight is \(W_{\rm up}\in\mathbb R^{d_{\mathrm{model}}\times d_{\mathrm{bottleneck}}}\), the relevant feature subspace is the span of its **columns** in residual coordinates. Project \(G\) rowwise into that subspace to obtain \(P\). If an implementation uses a numerical rank cutoff, its reported capacity is for the resulting retained span. [Live-token adapter](../../../kam_live_token_factorial.py)

Use the actual represented endpoints \(Z_+,Z_-\) to measure the odd displacement \(O=(Z_+-Z_-)/2\). Finite arithmetic in the up output, residual addition, or endpoint rounding can give \(O\) a component outside the nominal up span. Write \(O=O_{\parallel}+O_{\perp}\) for its rowwise orthogonal decomposition. Then the physical slope prediction keeps both terms.

\[
\langle G,O\rangle_F
=\langle P,O_{\parallel}\rangle_F
 +\langle G-P,O_{\perp}\rangle_F.
\]

The second term is signed and is bounded in absolute value by \(\|G-P\|_F\|O_{\perp}\|_F\). Report the full slope and the off-span term or its magnitude bound when comparing the issued edit with ideal capacity. The in-span bound applies to \(O_{\parallel}\) at its own norm. Applying it to the full represented edit requires exact inclusion or additional control of the off-span term. The analogous decomposition applies to the represented midpoint displacement for an even contrast.

In the reader-metric experiment the gradient comes from a frozen FP32 shadow suffix and a fixed gold-answer score. The theorem concerns its local linear prediction. Native finite-dose response, disagreement between numeric paths, and whether a training procedure or inference policy finds an aligned write are separate measurements.

## Worked example and replay

For \(g=(3,0,4)\), the first two coordinates form the write subspace and \(p=(3,0,0)\). The largest unit-norm slope in the subspace is 3, compared with 5 for unrestricted writes. The unit donor \(u=(3/5,4/5,0)\) realizes a slope of \(9/5\). Its normalized gain is \((3/5)(3/5)=9/25\). Both the accessible fraction and the donor alignment are needed to explain the realized first-order slope.

![Two views of the 3–4–5 example show the gradient projection into the allowed plane and the donor direction within that plane.](reader-value-capacity.png)

The six statements compile with warnings as errors under Lean 4.23.0 and built Mathlib v4.23.0 at 37df177aaa770670452312393d4e84aaad56e7b6. The exact audit lists `propext`, `Classical.choice`, and `Quot.sound`. [Lean audit](lean-axioms.txt) · [Vector figure](reader-value-capacity.pdf)

~~~sh
sh scripts/replay_inputs/frozen_suffix_reader_metric/formal/check.sh /path/to/mathlib /path/to/lean
python scripts/replay_inputs/frozen_suffix_reader_metric/formal/plot_reader_value_capacity.py --out /tmp/reader-value-capacity
~~~
