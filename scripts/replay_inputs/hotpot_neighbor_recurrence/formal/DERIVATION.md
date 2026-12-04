# How much can the evidence neighborhood move?

A rank coordinate averages the comparison \(C(g,c)\), where \(g\) and \(c\) are marked evidence and editorial scores. The comparison is 1 for a win, 1/2 for a tie and 0 for a loss. A strictly increasing score transformation preserves both order and ties, so it preserves the coordinate exactly.

If both recorded scores move by at most \(\eta\), their difference moves by at most \(2\eta\). Only pairs with \(|g-c|\le 2\eta\) can change their comparison. The maximum change of any one comparison is 1. Therefore the entire rank coordinate changes by at most the fraction of pairs inside that score band.

Write \(d(x,y)\) for the root-mean-square distance between score profiles. The triangle inequality gives
\[
  |d(x',y')-d(x,y)|\le d(x,x')+d(y,y').
\]
If every profile moves by at most \(\delta\), each distance can change by at most \(2\delta\). Fix one anchor and compare any accepted neighbor with a rival. The relevant distances may move toward one another by at most \(4\delta\). A gap of more than \(4\delta\) between the eighth and ninth old neighbors therefore certifies the full strict set of eight. A smaller gap leaves the set open under this certificate. The result holds for exact metric distances. The empirical table applies it to distances evaluated in binary64.

Lean 4.23.0 and Mathlib 4.23 verify five statements with warnings treated as errors. These cover invariance under a strictly increasing score transform, score-gap comparison stability, the finite average comparison bound, the two-endpoint metric bound and the strict neighbor comparison. [Lean proof](ScoreNeighborhoodStability.lean) · [Exact axiom audit](lean-axioms.txt) · [Applied result](../RESULT.md)
