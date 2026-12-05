# A sharp trade-off for the initial protected Natural Questions update

The 16 basis articles give one mean answer gradient \(G\) and a nuisance span \(N\) spanned by gradients from the same articles with their answer witness removed. Both are expressed outside the existing parent write span. The ordinary unit gradient step achieves initial evidence-present gain \(\|G\|_F\). The protected step stays perpendicular to \(N\), so it can use only the part of \(G\) perpendicular to \(N\). We can solve the whole fixed-size trade-off exactly. [Measured basis geometry](../RESULT.md)

Let \(g=G/\|G\|_F\). Write \(a=\|\Pi_Ng\|_F\) and \(b=\|(I-\Pi_N)g\|_F\), so \(a^2+b^2=1\). Set a cap \(\tau\) on the norm of the part of the unit-budget edit that lies in \(N\). Its normalized linearized gain is at most
\[
\Gamma(\tau)=
\begin{cases}
a\tau+b\sqrt{1-\tau^2},&0\le\tau<a,\\
1,&\tau\ge a.
\end{cases}
\]
For each \(\tau\), select in-span and perpendicular directions parallel to the corresponding gradient components. In the measured six conditions both components are nonzero. The formula is then attainable at fixed norm. A cap of 25% corresponds to at most 6.25% of the squared step norm in the span. The resulting loss-change budget for an individual removed article depends on its gradient.

## Worked derivation

Let the two component norms of the edit be \(x\) and \(y\). Cauchy–Schwarz bounds the normalized gain by \(ax+by\). Feasibility gives \(x\le\tau\) and \(x^2+y^2\le1\). When \(\tau\ge a\), take \((x,y)=(a,b)\) and reach the unconstrained optimum. For \(\tau<a\), set \(h=\sqrt{1-\tau^2}\). Both the unit disk bound \(\tau x+hy\le1\) and \(ah-b\tau\ge0\) hold. The exact identity
\[
h[\Gamma(\tau)-(ax+by)]
 = b(1-\tau x-hy)+(ah-b\tau)(\tau-x)
\]
shows the loss from leaving the maximizing point. Each term is nonnegative, and both terms vanish for \((x,y)=(\tau,h)\). The second term also certifies that a nearly optimal subcritical step has to approach the cap whenever \(ah-b\tau\) stays away from zero.

## What this says about the six measured conditions

The ideal gain at zero span motion is **29.56%–32.03%** of the ordinary initial gradient gain. A cap of **25%** raises the ceiling to **52.50%–54.69%**. Recovering the entire initial direction requires allowing **94.73%–95.53%** of the step norm in the nuisance span. The odd and SiLU estimates are close within each of the three seed pairs. The separate finite intervention tests what these directions do to held-answer likelihood and distribution drift in the actual BF16 reader. [Course figure](https://www.raulv.dev/KAM/results.html#nq-protection-frontier) · [Figure replay](plot_protection_frontier.py) · [Fresh finite comparison](../../nuisance_weight_dose/EVALUATION_PROSPECT.md)

## Verification

Lean 4.23.0 and Mathlib v4.23.0 check the sharp two-coordinate upper bound, an attaining point, and the gap certificate. The reduction to those two coordinates uses the Frobenius-orthogonal decomposition and Cauchy–Schwarz. Run `sh check.sh MATHLIB LEAN` to compile with warnings as errors and compare the three entries in the axiom audit. The audit contains only the standard axioms. [Lean source](NuisanceFrontier.lean) · [Axiom audit](lean-axioms.txt)
