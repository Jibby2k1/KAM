# The independent score objective and the scored causal pairs

Let the query and key each be uniform over the two unit coordinate vectors \(e_0,e_1\). Dot attention has score matrix \(I\) on the four possible pairs. Approximate it by a rank-one score matrix \(l r^\mathsf T\).

The independent objective evaluates all four entries. Its unnormalized error is
\[
1+(1-l_0r_0-l_1r_1)^2+(l_0r_1-l_1r_0)^2.
\]
A rank-one matrix that keeps the first coordinate attains the minimum of one. If the model sees only matching query and key indices, that same approximation misses the second diagonal entirely. The rank-one all-ones matrix matches both observed diagonal entries exactly.

Keep the query and key marginals unchanged and pair only crossed indices. The all-ones rank-one matrix now gets both observed entries wrong. The first-coordinate approximation matches both. Consequently identical query and key moments, and even an exact solution to the independent-moment problem, leave the optimal approximation on actual pairs underdetermined.

| Rank-one approximant | Independent pair MSE | Matching pairs MSE | Crossed pairs MSE |
| --- | ---: | ---: | ---: |
| First coordinate | 0.25 | 0.50 | 0 |
| All ones | 0.50 | 0 | 1 |

These calculations concern score error. Whether an error changes a selected list additionally depends on the gap at its boundary. For a strict score pair separated by \(d\), the squared two-coordinate perturbation necessary to tie or reverse is at least \(d^2/2\). Moving each score toward the other by \(d/2\) attains the tie. Both finite statements are verified in IndependentScoreMoments.lean. The empirical evaluation tests actual causal score error and shortlist behavior separately.
