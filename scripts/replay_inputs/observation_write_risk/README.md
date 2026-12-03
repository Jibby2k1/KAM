# E715 What rank-only observations identify about a write

A finite world roster assigns nonnegative weights \(p_w\), observed data \(o(w)\), and write targets \(y_w\) in a real inner-product space. A prediction rule with exactly this information produces \(z(o(w))\). On a positive-mass observation cell, \(m(o)\) is the mean of its targets weighted by \(p_w\). A zero-mass cell contributes zero loss. With normalized weights, risk is the expected squared error.

Lean proves

\[
R(z)=R(m)+\sum_w p_w\|m(o(w))-z(o(w))\|^2.
\]

The cross term vanishes because the weighted residual on each observation fiber is zero. This makes the conditional mean optimal and unique on positive-mass fibers. An exact prediction rule exists precisely when the target is constant across the positive-mass worlds of every observation fiber. Independent finite randomization cannot beat the conditional mean. The result applies to any predictor using only that observation, regardless of how it was learned. Any extra predictive side information changes the observation map.

For a fine observation \(f\) from which the coarse observation \(o\) is deterministically recoverable, let \(m_f,m_o\) denote their conditional means. Then the reduction in optimal risk is
\[
R(m_o)-R(m_f)=\sum_w p_w\|m_f(f(w))-m_o(o(w))\|^2.
\]
The gain is strictly positive exactly when a conditional mean moves on a positive-mass world. Taking the coarse observation to be constant recovers the within- and between-cell variance decomposition. The earlier E066 finite-prefix package proves the scalar nested-information identity with a factorized class law. E715 works directly from finite world weights and admits vector write targets. The application to a fixed-rank write and its worst-case interval is separate from that classical identity.

## Worst case without a prior

Two worlds with the same observation and target writes \(y_0,y_1\) force a worst-case squared error of at least \(\|y_0-y_1\|^2/4\). Their midpoint attains equality. This statement even works in an arbitrary real normed space. For a scalar write whose exact admissible set is an interval, the supremum loss of a fixed prediction is the larger squared error at the two endpoints. On a nonempty open interval, continuity supplies the same supremum by closure. That supremum is approached from the interior. The unique scalar minimax prediction is the midpoint.

## Fixed-winner examples

The Lean control reuses the exact E705 winner and held-write equations. With held base odds \(4:1\) and offsets \(-\log 2,\log 2\), both observed rankings and the held winner agree, while the group-indicator writes are \(2/3,8/9\). Under the equal two-world prior, the Bayes mean is \(7/9\) and the minimum squared risk is \(1/81\). The same value happens to be the minimax risk for these two worlds. Different prior weights can change the Bayes mean and risk without changing the ranking data.

Allow every offset compatible with E705's original strict observations. The exact held write interval becomes \((1/2,16/17)\) with the held winner still fixed. The unique minimax prediction over this interval is \(49/68\), with squared supremum \(225/4624\). The finite-prior and full-interval calculations concern different sets of possible worlds.

The independent rational replay covers 256 vector-valued finite rosters, both E705 calculations and the 64 generated E710 score worlds. The E710 score risk is \(21/64\) with no task sign, \(5/64\) with the task sign, and \(21/64\) with the independent nuisance sign. Thus the task sign buys exactly \(1/4\) in squared score risk while leaving the unresolved magnitudes within each sign cell. The replay concerns the known generated law and the score information in its observations.

## Replay

Run check.sh with absolute paths to a built Mathlib v4.23.0 checkout, the Lean 4.23.0 executable and optionally a Python 3.11+ executable. It checks the inherited E705 sources, builds the proof with warnings treated as errors, and replays the standard-axiom audit and the exact fixture.
