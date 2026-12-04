# Whole-family stability of a ridge-logistic covariance score

Let \(M\) be the unrestricted real interaction matrix. The parameter space uses the Frobenius inner product and norm. A family can contain one scored layout or a fixed weighted average of layouts. For each layout \(j\) in family \(i\), absorb the binary truth sign \(t_{ij}\in\{-1,+1\}\) into the interaction difference \(X_{ij}=t_{ij}D_{ij}\) and the stock offset \(b_{ij}=t_{ij}s_{ij}\). The normalized family weights satisfy \(w_{ij}\geq 0\) and \(\sum_j w_{ij}=1\). The objective is
\[
 F_S(M)=\frac1N\sum_{i=1}^N \phi_i(M)+\frac{\lambda}{2}\|M\|_F^2,\qquad
 \phi_i(M)=\sum_j w_{ij}\log\big(1+e^{-b_{ij}-\langle M,X_{ij}\rangle_F}\big),
 \qquad\lambda>0.
\]
The clause experiment uses a single prespecified training layout per labeled family. Two scored layouts appear in its separate held strict-pair rule. Keeping both training layouts with half weights would preserve family normalization. Every statement here fixes the stock and train/held design except for the declared replacement. [Registered clause convex fit](PROTOCOL.md)

## Deterministic replacement radius

For the usual sigmoid \(\sigma\), one layout's gradient at margin \(m=b+\langle M,X\rangle_F\) is \(-\sigma(-m)X\). Its Hessian is \(\sigma(m)\sigma(-m)(X\otimes X)\), a positive-semidefinite rank-one operator. Thus \(\|\nabla\phi_i(M)\|_F\leq B_i:=\sum_j w_{ij}\|D_{ij}\|_F\) for every \(M\), for arbitrary finite stock values. A bound \(B\) on each layout norm also bounds \(B_i\). The nonnegative data loss and positive ridge give coercivity and continuity in finite-dimensional matrix space, hence existence. The ridge gives uniqueness and strong monotonicity of the full gradient, with constant \(\lambda\). In exact arithmetic an optimum is stationary.

Replace one family \(i\) by \(i'\), keeping \(N\) fixed. Write \(x=M_S\), \(y=M_{S'}\) and \(\delta=x-y\). Evaluate the replacement gradient difference at the old optimizer,
\[
 \nabla F_{S'}(x)-\nabla F_S(x)
  =\frac{\nabla\phi_{i'}(x)-\nabla\phi_i(x)}{N}.
\]
With \(\nabla F_S(x)=\nabla F_{S'}(y)=0\), apply strong monotonicity and Cauchy–Schwarz,
\[
 \lambda\|\delta\|_F^2
 \leq \langle\nabla F_{S'}(x)-\nabla F_{S'}(y),\delta\rangle_F
 \leq \frac{\|\nabla\phi_{i'}(x)-\nabla\phi_i(x)\|_F}{N}\|\delta\|_F.
\]
The zero-distance case is immediate. Dividing otherwise yields
\[
 \|M_S-M_{S'}\|_F
 \leq\frac{\|\nabla\phi_{i'}(x)-\nabla\phi_i(x)\|_F}{\lambda N}
 \leq\frac{B_i+B_{i'}}{\lambda N}
 \leq\frac{2B}{\lambda N}.
\]
The same first bound holds with \(x\) replaced by \(y\), by using \(F_S\) for strong monotonicity. The minimum of the two evaluated gradient-difference norms is valid when both fits are available. Neither worst-case feature norm needs to bound the unchanged families for this given pair of datasets. Replacing several predeclared families uses the corresponding sum of gradient differences or feature bounds.

For an approximate original solve \(\hat x\), a single candidate replacement gives a radius to the exact replacement minimizer of
\[
 R_{i,i'}(\hat x)=\frac1\lambda
 \left\|\nabla F_S(\hat x)+
  \frac{\nabla\phi_{i'}(\hat x)-\nabla\phi_i(\hat x)}{N}\right\|_F.
\]
This is a one-fit certificate evaluated on the fixed original candidate. If the replacement is also approximate, add its certified gradient residual divided by \(\lambda\). A direct error enclosure for each evaluated gradient can be included by triangle inequality. Comparing printed floating-point norms alone supplies a numerical estimate.

## Strict decisions with a fixed stock score

For a fixed held layout use the signed margin \(m_j(M)=t_j(s_j+\langle M,D_j\rangle_F)\). The shared stock score cancels under a change of fitted matrix. Whenever the matrix difference is at most \(R\), that layout's margin changes by at most \(R\|D_j\|_F\). Both held layouts retain a strict correct decision if each original margin exceeds its individual bound. A convenient sufficient condition is
\[
 \min(m_1(x),m_2(x))>R\max(\|D_1\|_F,\|D_2\|_F).
\]
A sufficiently negative original margin, \(m_j(x)<-R\|D_j\|_F\), certifies that the family remains a failure. Equality at either threshold can yield a tie. If the held stock itself changes, its absolute signed change also enters the layout's radius. The result is local to these fixed features and does not identify evidence causally.

For a finite owner-held exercise, freeze the training prefix, \(\lambda\), the allowed incoming families, and held layouts before computing coverage. Report the finite replacement roster, observed feature norm summaries, both nominal and residual-aware radii, certified strict successes and certified failures, and the share still uncertified. A more useful protocol can compute the exact gradient-difference radii at the original fit for each frozen incoming row and take the maximum over the declared roster. This tests whether the broad feature-norm certificate is vacuous without adding new refits. Report outcomes across the original fixed fits conditionally. A separate held sampling model and uncertainty analysis would be needed for a population accuracy or generalization claim.

## Sharpness and feature tails

For \(B>0\), take scalar \(M=m\), one signed family experiment with feature \(+B\) and a replacement \(-B\). Give both signed stock \(-K\). The other \(N-1\) feature values are zero. The positive-feature optimum \(m_K\) is positive and satisfies
\[
 \lambda m_K=\frac{B}{N}\sigma(K-Bm_K),
 \qquad 0<m_K<\frac{B}{\lambda N}.
\]
The negative-feature optimum is \(-m_K\). As \(K\to\infty\) the sigmoid tends to one uniformly over this bounded optimum range. The distance tends to \(2B/(\lambda N)\). Thus the constant is sharp as a supremum over the allowed fixed stocks and signed features. Finite stock and finite margins need not attain it. The signed-margin threshold is also open in a scalar exact witness because an admissible displacement can reduce a positive margin at the cutoff to zero.

Generated Gaussian feature families generally lack one finite deterministic feature cap over all possible samples. The bound using the two feature norms or measured family gradients remains valid for every realized finite replacement. An empirical maximum bounds only the exact roster it covered. Extending a certificate to fresh Gaussian replacements would need a separately verified tail event for the actual generator and feature transform, or an explicit clipping change to the objective. A cap on a primitive Gaussian coordinate does not automatically bound an interaction matrix. The Gaussian caveat concerns this radius. Other risk and parameter estimates can use different assumptions. Selection of \(\lambda\), normalization, learned stock, and learned representations remain fixed. Retraining those can change more than the one registered loss summand. The theorem concerns exact unrestricted regularized fitting or fits with certified residuals. It provides no convergence or replacement claim for the factorized AdamW or unconstrained AdamW trajectories in the comparator study.

## Prior work and Lean scope

This is an application of classical regularized empirical-risk stability to the fixed stock, whole-family, two-layout scorer. Bousquet and Elisseeff establish the general regularization stability framework and discuss thresholded classification. Shalev-Shwartz, Shamir, Srebro and Sridharan analyze regularized empirical optimization and replace-one comparisons in Section 4.2. Shalev-Shwartz and Ben-David's Section 13.3 and Corollary 13.6 give the standard fitting/stability argument for convex Lipschitz losses with a squared norm, under their penalty convention. The analysis above directly uses the bounded logistic slope and gradient cancellation to bound this particular parameter and decision change. [Bousquet and Elisseeff, 2002](https://www.jmlr.org/papers/v2/bousquet02a.html) · [Shalev-Shwartz et al., 2010](https://www.jmlr.org/papers/v11/shalev-shwartz10a.html) · [Shalev-Shwartz and Ben-David, Chapter 13](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf)

The project's existing directional ridge proof verifies exact real logistic/softplus slopes, convex lower support, Frobenius specialization and gradient-based numerical-optimization bounds. The shared-stock proof verifies the open strict threshold for a different common-gain perturbation. The new Lean file keeps logistic differentiation in this written derivation. It checks the weighted-family gradient norm, strong-monotonicity-to-distance step, exact and approximate replacement inequalities, fixed-stock two-layout sign certificate, and exact threshold tie witness. [Existing directional ridge proof](../retrieval_directional_ridge_certificate_lean/README.md) · [Existing stock threshold](../../../docs/research/ClauseStockScale.lean) · [New Lean proof](../../../docs/research/CovarianceRidgeStability.lean) · [Axiom output](../../../docs/research/covariance-ridge-stability-lean-audit.txt)
