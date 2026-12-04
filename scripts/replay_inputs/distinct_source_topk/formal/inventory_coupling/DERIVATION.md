# How different-sized source groups can preserve a sparse read

Fix the query, the source identities and the top-\(k\) budget. Inside group \(g\), use the uniform law \(\mu_g\) on its \(n_g\) physical slots. With score \(s\) and vector value \(v\), define
\[
 A_g=\mathbb E_{\mu_g}e^s,\qquad B_g=\mathbb E_{\mu_g}(e^s v),
 \qquad L_g=\log A_g,\qquad U_g=B_g/A_g.
\]
The policy selects a set \(S\) using \(L_g\). Its two-stage weighted read simplifies to
\[
 R_S=\frac{\sum_{g\in S}B_g}{\sum_{g\in S}A_g}.
\]
Thus after source selection the read is a single softmax over the retained physical slots, using corrected scores \(s_i-\log n_g\). Replicating a complete group's inventory preserves its empirical law, even when it contains different values. More generally the read is invariant whenever \((A_g,B_g)\) are unchanged for every group. Adding copies of just one heterogeneous observation can change both moments.

## Certifying which groups survive

Match the two inventories inside each verified source with any nonnegative coupling \(\pi_g(i,j)\) whose marginals are the two uniform laws. This permits different inventory sizes. If all positive-mass matches satisfy \(a_g\le \Delta_{gij}=s'_{gj}-s_{gi}\le b_g\), then
\[
 \exp(L'_g-L_g)=
 \frac{\sum_{ij}\pi_g(i,j)e^{s_{gi}}e^{\Delta_{gij}}}
      {\sum_{ij}\pi_g(i,j)e^{s_{gi}}}.
\]
The right-hand side is a weighted average of \(e^\Delta\), so
\(L'_g-L_g\in[a_g,b_g]\). All selected groups stay strictly ahead of all rivals when
\[
 L_g-L_h>b_h-a_g\qquad(g\in S,\ h\notin S).
\]
For independent error intervals this is sharp. Applying a uniform shift \(a_g\) to one selected group and \(b_h\) to one rival attains the two adverse endpoints. Equality can preserve selection under a particular fixed tie rule.

## Bounding the resulting write

On a shared \(S\), put both Gibbs laws on the single common set of matched triples \((g,i,j)\). Their base weight is \(\pi_g(i,j)\) and their scores are \(s_{gi}\) and \(s'_{gj}\). The marginals recover exactly the two original reads \(R\) and \(R'\). Let \(\omega\) be the range of \(\Delta\) on the retained matches, \(P,Q\) the old and new Gibbs laws, and \(D_0,D_1\) the old and new value diameters. The existing sharp finite softmax bound controls total variation by \(\tanh(\omega/4)\). Applying it once on the lift gives
\[
 \|R'-R\|\le \min\left\{
 D_0\tanh(\omega/4)+\mathbb E_Q\|v'-v\|,
 D_1\tanh(\omega/4)+\mathbb E_P\|v'-v\|
 \right\}.
\]
For example, add and subtract \(\mathbb E_Q v\). The first difference costs the new-law average value displacement. The second compares two expectations of the same values. Cancel their common probability mass and bound the distance of the remaining two convex averages by \(D_0\). This charges the score perturbation once across both normalization stages. [Sharp finite Gibbs bound](../../../robust_write_gap/sharp/README.md)

Suppose each copy is within \(\epsilon\) in score and \(\rho\) in value norm of its source's canonical pair. A canonical gap greater than \(2\epsilon\) certifies both layouts. One layout is within \(\rho+D\tanh(\epsilon/2)\) of the canonical read, where \(D\) is the canonical value diameter on the selected support. Comparing two layouts gives \(2\rho+D\tanh(\epsilon)\) by working directly on their common atoms with the canonical values. These estimates are independent of the copy counts. They require the score and value envelopes at the actual query, including any context or positions affected by repacking.

When the selection changes, let \(\alpha\) be the old dropped mass and \(\beta\) the new gained mass. On the nonempty intersection, let \(\omega_I\) be the matched score-change range. The total variation across the union is bounded by
\[
 \max(\alpha,\beta)+(1-\max(\alpha,\beta))\tanh(\omega_I/4).
\]
Indeed the common support gets mass at least \(1-\max(\alpha,\beta)\) in both reads. Their normalized laws there overlap by at least \(1-\tanh(\omega_I/4)\). Near a top-one tie, a small score change can swap the whole value diameter if there is no support or mass guarantee.

## Partial replication and the need for provenance

Suppose the old and new within-source laws \(\mu,\nu\) share a list of possible exact types \((s,v)\), and let \(t=\operatorname{TV}(\mu,\nu)\). With \(m\le e^s\le M\), \(m>0\) and \(r=M/m\), cancel their common mass to get
\[
 |\log\mathbb E_{\mu}e^s-\log\mathbb E_{\nu}e^s|\le\log(1+(r-1)t).
\]
All mass initially at a lowest-score atom, with fraction \(t\) then transferred to a highest-score atom, attains the bound. After exponential weighting and normalization, the total variation is at most \(rt/(1+(r-1)t)\). The weighted common mass is at least \(m(1-t)\), and the unmatched weighted mass on each side is at most \(Mt\). Equality is attained when the shared and disjoint masses sit at the two extreme weights. If \(q\) additional copies of one type are appended to \(n\) slots and its original proportion is \(p\), then \(t=q(1-p)/(n+q)\).

The scores and values alone leave provenance underdetermined. Consider scores \((\epsilon,\epsilon,0)\), values \((1,1,-1)\), \(\epsilon>0\), and a top-two source budget. If the first two slots are independent sources, the grouped write is \(1\). If they are copies of one source, the grouped write is \(\tanh(\epsilon/2)\). Any deterministic rule receiving only those three score-value pairs must issue the same prediction in both worlds. The triangle inequality gives a worst-case absolute error of at least half their separation, \(1/(e^{\epsilon}+1)\). The midpoint attains this lower bound. As the positive score gap shrinks to zero, the lower bound approaches 1/2 while the input scores can be exact. The missing information is the source identity itself. Grouping by a coarse document tag can also change the write when scores inside that group agree exactly. [Three checked lower-bound statements](SourceProvenanceLowerBound.lean) · [Axiom audit](provenance-axioms.txt)

For fixed support, independent slot-score perturbations use the covariance of physical values in the stock-weighted score pairing. A common score shift to one source uses the covariance of group values \(U_g\) instead. In each case the rank is the affine dimension of the relevant selected values. Selection among different source IDs can still yield a low-rank write when their values agree. Derivative equality under exact replication requires equal copied computations in a parameter neighborhood. A pointwise score or value error envelope provides stability of the read at that point. [Checked covariance identity](../../../native_score_operator_geometry/formal/README.md)

Lean checks the finite marginal identities, mass and log-score sandwich, strict cutoff and extremal endpoint construction, and the scalar lifted expectation identities. The normed-vector write inequalities and partial replication estimates are analytic here. A separate Lean file verifies the exact provenance minimax bound. [Lean statements and reproduction](LEAN_VERIFICATION.md) · [Generated exact-replica study](../../RESULT.md)
