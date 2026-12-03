# When reference coverage transfers to another target roster

A ridge residual is a quadratic form in the target feature. Let \(M=P_B-P_A\) compare the residual operators of two fixed observation designs. Their directional gain can be written \(g(x)=\langle x,Mx\rangle\). For two targets \(x,y\), split their gain difference into \(\langle x-y,Mx\rangle+\langle y,M(x-y)\rangle\). Cauchy–Schwarz and the operator norm give

\[
|g(x)-g(y)|\le\|M\|_{\mathrm{op}}(\|x\|+\|y\|)\|x-y\|.
\]

Pair a reference and an audit roster with common nonnegative weights that give the desired marginals. If each target has norm at most \(R\), the difference between the two weighted gains is at most \(2R\|M\|_{\mathrm{op}}\) times the weighted mean paired distance when the weights sum to one. The proof works for every supplied finite coupling, so any coupling's distance gives a certificate. The registered audit must estimate these quantities separately from selecting examples on the reference. A high reference gain can fail to transfer when the two target rosters differ in the relevant geometry.

The exact real example \(x=1,y=1-\epsilon\) and the identity operator approaches the constant two as \(\epsilon\) decreases. Orthogonal reference and audit directions can reverse the preference between two diagonal residuals. These are finite deterministic statements about a fixed pair of designs. They supply no unseen-label or sampling guarantee.

Lean 4.23.0 plus built Mathlib at `37df177aaa770670452312393d4e84aaad56e7b6` verifies seven theorems. [One-step information and increasing marginal gains](../retrieval_bridge_information_lean/README.md)
