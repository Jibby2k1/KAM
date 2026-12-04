# Finite centered mass edits on a fixed bank

Fix a finite selected set \(S\) with positive stock probabilities \(p_i\) summing to one. For a feature \(g_i\), define its stock mean \(\mu=\sum_{i\in S}p_i g_i\) and centered value \(h_i=g_i-\mu\). Choose a dose \(\beta\) such that each \(1+\beta h_i\) is positive. Add \(\delta_i=\log(1+\beta h_i)\) to the stock scores. The resulting softmax masses on \(S\) are exactly
\[
q_i=p_i(1+\beta h_i).
\]
The factors sum to one under \(p\), so the selected-bank exponential partition is unchanged when the score edit is added to arbitrary stock logits. The normalization assigns zero mass outside \(S\). [Lean proof](CenteredLinearMassTilt.lean)

For values \(V_i\) in a real module, the exact change to their weighted average is
\[
\sum_{i\in S}(q_i-p_i)V_i
=\beta\sum_{i\in S}p_i(g_i-\mu)V_i
=\beta\,\operatorname{Cov}_p(g,V).
\]
This holds at finite feasible dose. The logarithmic score edit is what makes the probability change linear in \(\beta\). Earlier proofs study the covariance derivative of exponential tilts or the finite probability change of one binary group. [Exponential-tilt derivative](../../fixed_key_local_write/FixedKeyMoments.lean) · [Binary-group mass](../../rare_group_mass_mechanism/formal/RareGroupMass.lean)

For \(\beta\ge0\), let \(h_{\min},h_{\max}\) be the attained extrema on \(S\). The score range is \(\log[(1+\beta h_{\max})/(1+\beta h_{\min})]\). Exponentiating and multiplying by the positive denominator gives the exact budget test
\[
\delta_{\max}-\delta_{\min}\le R
\quad\Longleftrightarrow\quad
\beta(h_{\max}-e^R h_{\min})\le e^R-1.
\]
With \(R\ge0\) and nonconstant \(g\), the centered extrema straddle zero. The right-hand inequality then gives the maximum feasible dose by division. Applying an edit before selection requires a separate comparison to excluded scores. A represented implementation must also check actual score and mass words. [Existing selection guard](../../../../docs/research/StableGroupScoreShift.lean) · [General log-softmax oscillation](../../../../docs/research/LogSoftmaxOscillation.lean)

On a two-valued feature, the two log shifts define an affine function of \(g\) on the selected set. If that feature already lies in the dot-score span, a query update plus an irrelevant common score shift can realize this edit. Whether the shift is attainable for a particular parameterization depends on its available score directions. [Two-value theorem](CenteredLinearMassTilt.lean)

The checked three-level example uses \(p=(1/4,1/2,1/4)\), \(g=(0,1,3)\), and \(\beta=1/2\). It gives \(q=(3/32,7/16,15/32)\) and increases the weighted mean of \(g\) by \(19/32\). The proof concerns a fixed bank and a local readout.

Run the audit with Lean 4.23.0 and a built Mathlib v4.23.0 checkout at 37df177aaa770670452312393d4e84aaad56e7b6.

~~~sh
sh scripts/replay_inputs/centered_linear_mass_tilt/formal/check.sh /path/to/mathlib /path/to/lean
~~~

All 13 statements compile with warnings as errors. The exact audit lists propext, Classical.choice and Quot.sound. [Axiom audit](lean-axioms.txt)
