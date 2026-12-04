# What a common distance scale preserves

Let \(x_i\) be centered profiles and \(G_{ij}=\langle x_i,x_j\rangle\) their Gram matrix in the scaled physical coordinates. Then
\[
 d_{ij}^2=G_{ii}+G_{jj}-2G_{ij}.
\]
Subtracting the row and column averages and adding the grand average cancels the two diagonal contributions. Each row and column of \(G\) already averages to zero under centering. In matrix notation, with \(H\) the centering operator,
\[
 -\tfrac12 H D^2 H=G.
\]
If all corresponding pair distances change by the same factor \(s\), the centered Gram matrix changes by \(s^2\). For \(s>0\) the finite point clouds coincide up to a common scale and an orthogonal map on their centered spans. This follows because equality of Gram matrices makes a linear map sending each centered input vector to its corresponding output preserve the inner product on all linear combinations. The actual motion on named score axes can still be large. Relative distances also discard translation entirely.

To test a common scale, write the earlier and later distances among scale-fit families as \(a_p,b_p\). If \(A=\sum_p a_p^2>0\), the loss \(\sum_p(sa_p-b_p)^2\) has its unique minimum at \(s_*=\sum_p a_p b_p/A\). The excess loss is exactly \(A(s-s_*)^2\). All \(a_p,b_p\) are nonnegative, so this unconstrained minimizer also solves the nonnegative fit. Evaluate its error over pairs made entirely of different families. Good prediction on those pairs estimates common-scale agreement without using them to fit the scale.

Lean checks the centered squared-distance identity, scaling of the resulting Gram entries, the scalar excess-loss formula and nonnegativity. The finite orthogonal-map consequence follows by the inner-product argument above. The follow-up uses approximate measured distances and reports both relative RMS residual and maximum residual. [Lean source](MetricStrain.lean) · [Axiom audit](lean-axioms.txt) · [Registered metric trial](../PROSPECT.md)
