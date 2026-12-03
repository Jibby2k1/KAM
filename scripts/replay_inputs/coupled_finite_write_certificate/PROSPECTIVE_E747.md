# E747 · A coupled finite exclusion test

E745 certified no exclusions using independent row intervals. Test whether respecting a common affine query and using directional witnesses from the tangent residual certifies any of the same finite 10% write gaps. Reuse the exact six checkpoint roles and both sealed input roles of E745. This is a follow-up on reused geometry. Targets, labels and outputs stay owner-local. No next-byte label, terminal vector, or E739 optimizer failure is an input.

For a direction \(u\), a match within \(0.1\|t\|_2\) requires the signed numerator \(N(a)=\sum_i c_i e^{Q_i a}\) to be nonnegative, with
\[
  c_i=p_i(u^\mathsf T W_i-\theta),\qquad
  \theta=\sum_i p_i u^\mathsf T W_i+
  (u^\mathsf Tt-0.1\|u\|_2\|t\|_2)/m .
\]
Replace the product of norms in this threshold with a certified upper bound. Use two fixed witnesses per row. The first is \(t\). The second is the residual from the original-budget tangent trust-ball fit. The tangent solve merely proposes a direction. All certificate operands, including the proposal's represented words, enter the bound independently.

Center the rows at the coefficient-weighted mean \(\bar Q_-\) of the strictly negative terms. By convexity of the exponential their total magnitude after this shift is at least \(C_- = \sum_{c_i<0}|c_i|\). Each shifted positive logit lies in \([-L_i,L_i]\) with outward \(L_i\ge R\|Q_i-\bar Q_-\|_2\). Use the straight line through upper enclosures of the exponential at the two endpoints as an upper bound on the interval. An outward intercept compensates for rounding the slope to a dyadic. If the enclosures define \(e^z\le A_i+B_i z\), then
\[
 e^{-\bar Q_-a}N(a)
 \le \sum_{c_i>0} c_i A_i-C_-+
 R\left\|\sum_{c_i>0} c_i B_i(Q_i-\bar Q_-)\right\|_2 .
\]
Also evaluate the first-order coupled bound formed by \(e^z\ge1+z\) for negatives and \(e^z\le1+z+(e^{L_i}-1-L_i)\) for positives. Use the same shift and bound the norm of the one shared linear term once. Certify exclusion if any valid upper is strictly negative. Verify a generated orthogonal case where the target-direction test fails and the tangent-residual direction succeeds. Verify a cancellation fixture where the independent box fails and the common-direction bound succeeds. Report each witness and bound separately, their union, and all role-wide eligible counts.

Use the same 1×, 2× and 4× coefficient radii. A certificate at a larger radius includes the smaller radius by set inclusion. A quiet interval failure or absence of a witness stays unresolved. Claims concern the exact retained represented chart, the exact represented head geometry and the declared coefficient norm. The results are conditional on these given inputs and six models.
