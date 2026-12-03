# E719 Local transfer of a weighted affine residual

Consider two observations on matched, ordered bank slots with the same coefficient coordinates. For weights \(p_i\ge0\), keys \(K_i\), and raw quadratic energy \(H_i\), set \(X=\operatorname{diag}(\sqrt p)[1,K]\) and \(h_i=\sqrt{p_i}H_i\). Define \(Y,\tilde h\) for the second observation in the same coordinates. Lean checks this staging, including the weighted square norm and the weighted value operator
\[
U z=\sum_i\sqrt{p_i}\,z_i v_i.
\]
If \(z_i=\sqrt{p_i}b_i\), this operator writes \(\sum_i p_i b_i v_i\). The coefficient space is finite dimensional, and the bank space is a real inner-product space.

Let \(P,Q\) be the orthogonal range projections for \(X,Y\). If \(\|X-Y\|\le\eta\), \(\|Xc\|\ge s_X\|c\|\), and \(\|Yc\|\ge s_Y\|c\|\) with both \(s_X,s_Y>0\), the checked bound is
\[
\|P-Q\|\le g := \min\{1,\max(\eta/s_X,\eta/s_Y)\}
\le \eta(1/s_X+1/s_Y).
\]

A vector \(Xc\) in the first range has the explicit comparison \(Yc\) in the second. Removing the second projection is contractive and removes \(Yc\) exactly. This limits the first directional residual to \((\eta/s_X)\|Xc\|\). The reverse statement uses \(s_Y\). In the decomposition \(P-Q=(I-Q)P-Q(I-P)\), the two output terms are orthogonal, as are the two input components. Symmetry of the projections controls \(\|Q(I-P)x\|\) using the reverse directional residual and \(\|(I-P)x\|\). This gives the maximum of the two constants. The unit cap follows by applying the same estimate with the two unconditional contraction bounds.

For \(r=(I-P)h\) and \(\tilde r=(I-Q)\tilde h\), Lean proves
\[
\begin{aligned}
\|r-\tilde r\|&\le \|h-\tilde h\|+g\|h\|,\\
\big|\|r\|^2-\|\tilde r\|^2\big|&\le(\|h\|+\|\tilde h\|)(\|h-\tilde h\|+g\|h\|),\\
\|Ur-\tilde U\tilde r\|&\le \|U-\tilde U\|\|h\|+\|\tilde U\|(\|h-\tilde h\|+g\|h\|).
\end{aligned}
\]
The vector estimate is also checked with an independently supplied projection-gap bound. One may swap the observations for a second certificate. For an experiment that normalizes each residual to unit norm, a further lower bound \(\varepsilon>0\) on both residual norms gives a direction-displacement bound \((\|h-\tilde h\|+g\|h\|)/\varepsilon\). Its proof checks the exact normalized-vector distance identity. Design conditioning and residual conditioning control different operations.

## Exact near-rank-loss example

Use four equal-weight slots and orthogonal sign columns \(a=(1,1,-1,-1)\), \(b=(1,-1,1,-1)\), and \(c=a\odot b\). The strong key column is \(a+b\) in both designs. The weak key column is \(\epsilon c\) in the first and \(\epsilon(a-b)\) in the second. Both rows use the literal negative sum of squared keys as radial energy. In weighted coordinates the design perturbation is \(\sqrt3\epsilon\) and the weighted energy input perturbation is \(\sqrt5\epsilon^2\). The first projection retains the Walsh \(c\) direction and the second annihilates it. The exact projection gap is one. The first residual is zero and the second has norm \(2-2\epsilon^2\), which the same Walsh value payload transmits. Both common affine value directions erase this change. The independent rational fixture uses \(\epsilon=1/1024\) and tests 128 more rotations.

## Scope and replay

E694 describes a fixed-bank tangent and its value-null directions. E719 compares two weighted observations after matching slots and coefficient coordinates. The local certificate takes measured or certified norm bounds as inputs, including a lower bound away from rank loss in each common coordinate system. A different ambient bank, an independently truncated numerical basis, a tiny residual before unit normalization, or a population transfer claim requires separate evidence.

Run check.sh with absolute paths to a built Mathlib v4.23.0 checkout, the Lean 4.23.0 executable and optionally Python 3.11+. This script checks the source manifest, rebuilds with warnings as errors, compares the standard-axiom audit, and reproduces the exact rational fixture.
